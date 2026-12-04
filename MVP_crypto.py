"""
mvp_crypto.py
=============
Script de inferência para o EventHorizon-Crypto (Transformer + BiLSTM).

Carrega um checkpoint .pt treinado (ver notebook de treino), processa um CSV
de OHLCV de BTC/USDT em resolução de 1 segundo, recalcula as mesmas 14
features usadas no treino, e devolve a previsão de direção para os
horizontes desejados (por padrão H0 = 5s).

IMPORTANTE (leia antes de usar):
- Este script é para fechamento técnico do projeto (portfólio), não para
  operar. O próprio treino mostrou que, após taxas maker reais, o PnL
  líquido some (ver testes de robustez). Nenhuma parte deste script emite
  recomendação de compra/venda com dinheiro real.
- A arquitetura passa TODO o lote de linhas pela LSTM como se fosse uma
  única sequência temporal (mesmo truque usado na validação do notebook).
  Ou seja: a previsão da última linha é influenciada pelas linhas
  anteriores do mesmo arquivo, na ordem em que aparecem. Passe o CSV em
  ordem cronológica e com o máximo de histórico recente que fizer sentido.
- É necessário um período de "aquecimento" (rolling windows de até 300s)
  antes das features ficarem estáveis. As primeiras 300 linhas são
  descartadas automaticamente, exatamente como no treino.
- O número de features (n_entradas) é auto-detectado a partir do
  checkpoint. Se você carregar um checkpoint treinado com a variante de
  20 features (funding rate / open interest / long-short ratio), o script
  vai avisar que a pipeline de features aqui (14 colunas) não bate, em vez
  de rodar silenciosamente com números errados.

Uso:
    python mvp_crypto.py --csv dados_btc_1s.csv --checkpoint mente_btc_365d_v2.pt
    python mvp_crypto.py --csv dados_btc_1s.csv --checkpoint mente_btc_365d_v2.pt --horizonte todos
    python mvp_crypto.py --csv dados_btc_1s.csv --checkpoint mente_btc_365d_v2.pt --saida previsoes.csv

CSV de entrada precisa ter, no mínimo, estas colunas:
    open_time, open, high, low, close, volume, taker_buy_base_volume
(open_time em algo que o pandas consiga parsear como datetime; se vier em
epoch em segundos ou ms, o script também tenta detectar isso.)
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# CONSTANTES DO TREINO (não mexer sem checar o notebook)
# ============================================================
HORIZONTES = [5, 15, 30, 60, 300, 900, 1800, 3600, 18000, 86400]
N_HORIZONTES = len(HORIZONTES)
RESOLUCAO_S = 1
FATOR = 5
INICIO_VALIDO = max(50, 300)

NOMES_HORIZONTE = {
    5: "5s", 15: "15s", 30: "30s", 60: "1min", 300: "5min",
    900: "15min", 1800: "30min", 3600: "1h", 18000: "5h", 86400: "1dia",
}

COLUNAS_OBRIGATORIAS = ["open_time", "open", "high", "low", "close", "volume", "taker_buy_base_volume"]


# ============================================================
# ARQUITETURA DO MODELO (copiada do notebook de treino)
# ============================================================
class AtencaoMultiCabeca(nn.Module):
    def __init__(self, dim, num_cabecas=4):
        super().__init__()
        self.num_cabecas = num_cabecas
        self.dim_cabeca = dim // num_cabecas
        self.scale = self.dim_cabeca ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        batch, seq, dim = x.shape
        Q = self.q_proj(x).view(batch, seq, self.num_cabecas, self.dim_cabeca).transpose(1, 2)
        K = self.k_proj(x).view(batch, seq, self.num_cabecas, self.dim_cabeca).transpose(1, 2)
        V = self.v_proj(x).view(batch, seq, self.num_cabecas, self.dim_cabeca).transpose(1, 2)
        atencao = (Q @ K.transpose(-2, -1)) * self.scale
        atencao = F.softmax(atencao, dim=-1)
        atencao = self.dropout(atencao)
        saida = (atencao @ V).transpose(1, 2).contiguous().view(batch, seq, dim)
        return self.out_proj(saida)


class BlocoTransformer(nn.Module):
    def __init__(self, dim, num_cabecas=4, dropout=0.1):
        super().__init__()
        self.atencao = AtencaoMultiCabeca(dim, num_cabecas)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.atencao(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class MenteTorch(nn.Module):
    def __init__(self, id_agente: int = 0, n_entradas: int = 14):
        super().__init__()
        self.id_agente = id_agente
        self.n_entradas = n_entradas

        self.embedding = nn.Sequential(
            nn.Linear(n_entradas, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )

        self.transformer = nn.ModuleList([
            BlocoTransformer(256, num_cabecas=8, dropout=0.1) for _ in range(6)
        ])

        self.lstm = nn.LSTM(
            input_size=256, hidden_size=128, num_layers=2,
            batch_first=True, dropout=0.2, bidirectional=True
        )
        self.proj_lstm = nn.Linear(256, 256)

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=256, num_heads=4, dropout=0.1, batch_first=True
        )

        self.residual_1 = nn.Linear(256, 256)

        self.cabecas = nn.ModuleList()
        for _ in range(4):
            self.cabecas.append(self._criar_cabeca('micro'))
        for _ in range(3):
            self.cabecas.append(self._criar_cabeca('intraday'))
        for _ in range(2):
            self.cabecas.append(self._criar_cabeca('swing'))
        self.cabecas.append(self._criar_cabeca('position'))

        self.horizon_embeddings = nn.ParameterList([
            nn.Parameter(torch.randn(1, 32) * 0.02) for _ in range(N_HORIZONTES)
        ])
        self.proj_embed = nn.Linear(256 + 32, 256)
        self.horizon_scales = nn.Parameter(torch.ones(N_HORIZONTES))

        self.cabeca_confianca = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid()
        )

        self.geracao = 0

    def _criar_cabeca(self, tipo: str) -> nn.Module:
        if tipo == 'micro':
            return nn.Sequential(
                nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.05),
                nn.Linear(64, 16), nn.GELU(), nn.Linear(16, 1), nn.Tanh()
            )
        elif tipo == 'intraday':
            return nn.Sequential(
                nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(128, 64), nn.GELU(),
                nn.Linear(64, 16), nn.GELU(), nn.Linear(16, 1), nn.Tanh()
            )
        elif tipo == 'swing':
            return nn.Sequential(
                nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.15),
                nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.15),
                nn.Linear(64, 32), nn.GELU(),
                nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1), nn.Tanh()
            )
        else:
            return nn.Sequential(
                nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(64, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1), nn.Tanh()
            )

    def carregar(self, caminho: str) -> bool:
        if os.path.exists(caminho):
            try:
                ck = torch.load(caminho, map_location='cpu')
                self.load_state_dict(ck['model_state_dict'], strict=False)
                self.geracao = ck.get('geracao', 0)
                return True
            except Exception as e:
                print(f"❌ Erro ao carregar checkpoint: {e}")
        return False


# ============================================================
# FUNÇÕES AUXILIARES DE FORWARD (copiadas do notebook)
# ============================================================
def montar_sequencia_curta(feats_chunk):
    anterior = torch.roll(feats_chunk, shifts=1, dims=0)
    anterior[0] = feats_chunk[0]
    return torch.stack([anterior, feats_chunk], dim=1)


def calcular_cabecas(x_curto, x_cross, x_longo, mente, n_horizontes=10):
    saidas = []
    for i in range(n_horizontes):
        if i < 4:
            x = x_curto * 0.7 + x_cross * 0.2 + x_longo * 0.1
        elif i < 7:
            x_base = x_curto * 0.4 + x_cross * 0.3 + x_longo * 0.3
            if i == 4:
                x = x_base + x_curto * 0.15
            elif i == 5:
                x = x_base + x_longo * 0.15
            else:
                x = x_base + x_longo * 0.3
        elif i < 9:
            x_base = x_longo * 0.6 + x_cross * 0.3 + x_curto * 0.1
            x = x_base + (x_curto if i == 7 else x_longo) * 0.1
        else:
            x = x_longo * 0.8 + x_cross * 0.2
        escala = mente.horizon_scales[i].clamp(0.5, 5.0)
        emb = mente.horizon_embeddings[i].expand(x.shape[0], -1) * escala
        x = mente.proj_embed(torch.cat([x, emb], dim=1))
        x = x + mente.residual_1(x) * 0.3
        saidas.append(mente.cabecas[i](x))
    return torch.cat(saidas, dim=1)


@torch.no_grad()
def inferir_em_lotes(mente, feats_t, n_horizontes, max_batch=20000, device="cpu"):
    """Roda o forward completo em chunks, replicando validar_bloco_honesto.
    Cada chunk usa estado da LSTM próprio (sem carregar entre chunks),
    exatamente como no notebook de validação."""
    mente.eval()
    N = len(feats_t)
    preds_all = torch.zeros((N, n_horizontes), dtype=torch.float32)
    for ini in range(0, N, max_batch):
        fim = min(ini + max_batch, N)
        feats_sub = feats_t[ini:fim]
        seq = montar_sequencia_curta(feats_sub)
        x = mente.embedding(seq)
        for bloco in mente.transformer:
            x = bloco(x)
        x_curto = x.mean(dim=1)
        lstm_out, _ = mente.lstm(x_curto.unsqueeze(0))
        x_longo = mente.proj_lstm(lstm_out.squeeze(0))
        x_cross, _ = mente.cross_attention(x_curto.unsqueeze(1), x_longo.unsqueeze(1), x_longo.unsqueeze(1))
        x_cross = x_cross.squeeze(1)
        preds = calcular_cabecas(x_curto, x_cross, x_longo, mente, n_horizontes=n_horizontes)
        preds_all[ini:fim] = preds.detach().cpu()
    mente.train()
    return preds_all


# ============================================================
# FEATURES (14 colunas — pipeline do df_total, ver notebook)
# ============================================================
def calcular_features_14(df: pd.DataFrame) -> np.ndarray:
    df = df.copy()
    cols_ohlc = ["close", "high", "low", "open"]
    df[cols_ohlc] = df[cols_ohlc].astype("float32")

    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema9 = close.ewm(span=9 * FATOR, adjust=False).mean()
    ema21 = close.ewm(span=21 * FATOR, adjust=False).mean()
    ema_spread = ((ema9 - ema21) / (close + 1e-9) * 100).clip(-5, 5)

    delta = close.diff()
    ganho = delta.clip(lower=0)
    perda = (-delta).clip(lower=0)
    avg_gain = ganho.rolling(14 * FATOR).mean()
    avg_loss = perda.rolling(14 * FATOR).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-9)
    rsi = (100 - (100 / (1 + rs))).fillna(50.0)

    macd_line = close.ewm(span=12 * FATOR, adjust=False).mean() - close.ewm(span=26 * FATOR, adjust=False).mean()

    bb_mid = close.rolling(20 * FATOR).mean()
    bb_std = close.rolling(20 * FATOR).std()
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_pos = ((close - bb_mid) / (bb_upper - bb_lower + 1e-9)).clip(-3, 3)

    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14 * FATOR).mean()

    macd_norm = (macd_line / (atr + 1e-9)).clip(-5, 5)
    vol_pct = (atr / (close + 1e-9) * 100).clip(upper=5.0)

    ret1 = close.pct_change(1) * 100
    ret5 = close.pct_change(5) * 100
    ret10 = close.pct_change(10) * 100

    corpo = (close - df["open"]).abs()
    sombra_baixa = np.where(close >= df["open"], df["open"] - low, close - low)
    sombra_alta = np.where(close >= df["open"], high - close, high - df["open"])
    score_padrao = np.zeros(len(df), dtype=np.float32)
    score_padrao += np.where((sombra_baixa > corpo * 2) & (sombra_alta < corpo * 0.5), 1.5, 0)
    score_padrao -= np.where((sombra_alta > corpo * 2) & (sombra_baixa < corpo * 0.5), 1.5, 0)
    score_padrao = np.clip(score_padrao / 2.0, -2.0, 2.0)

    hora = df["open_time"].dt.hour
    minuto = df["open_time"].dt.minute
    segundo = df["open_time"].dt.second
    tempo_s = hora * 3600 + minuto * 60 + segundo
    hora_seno = np.sin((tempo_s / 86400) * 2 * np.pi).astype(np.float32)
    dia_semana = df["open_time"].dt.weekday
    dia_seno = np.sin((dia_semana / 7) * 2 * np.pi).astype(np.float32)

    n = len(df)
    features = np.zeros((n, 14), dtype=np.float32)
    features[:, 0] = ret1.fillna(0).clip(-5, 5).to_numpy(dtype=np.float32)
    features[:, 1] = ret5.fillna(0).clip(-10, 10).to_numpy(dtype=np.float32)
    features[:, 2] = ret10.fillna(0).clip(-15, 15).to_numpy(dtype=np.float32)
    features[:, 3] = ema_spread.fillna(0).to_numpy(dtype=np.float32)
    features[:, 4] = ((rsi - 50) / 50).fillna(0).to_numpy(dtype=np.float32)
    features[:, 5] = macd_norm.fillna(0).to_numpy(dtype=np.float32)
    features[:, 6] = bb_pos.fillna(0).to_numpy(dtype=np.float32)
    features[:, 7] = vol_pct.fillna(0).to_numpy(dtype=np.float32)
    features[:, 8] = score_padrao

    taker_buy_ratio = (df["taker_buy_base_volume"] / df["volume"].replace(0, 1e-9)) - 0.5
    features[:, 9] = taker_buy_ratio.clip(-0.5, 0.5).fillna(0).to_numpy(dtype=np.float32) * 2

    features[:, 10] = 0.0  # sync_score (indisponível sem par ETH — igual ao treino)

    vol_mean = df["volume"].rolling(60 * FATOR).mean()
    vol_std = df["volume"].rolling(60 * FATOR).std()
    vol_zscore = ((df["volume"] - vol_mean) / (vol_std + 1e-9)).clip(-4, 4) / 4
    features[:, 11] = vol_zscore.fillna(0).to_numpy(dtype=np.float32)

    features[:, 12] = hora_seno
    features[:, 13] = dia_seno

    return features


# ============================================================
# CARGA DO CSV
# ============================================================
def carregar_csv(caminho_csv: str) -> pd.DataFrame:
    df = pd.read_csv(caminho_csv)

    faltando = [c for c in COLUNAS_OBRIGATORIAS if c not in df.columns]
    if faltando:
        raise ValueError(
            f"CSV não tem as colunas obrigatórias: {faltando}. "
            f"Necessário: {COLUNAS_OBRIGATORIAS}"
        )

    # open_time: tenta datetime direto; se falhar, tenta epoch (s ou ms)
    # (usa pd.api.types em vez de np.issubdtype pois dtypes "modernos" do
    # pandas, como StringDtype, não são compreendidos pelo numpy)
    if not pd.api.types.is_datetime64_any_dtype(df["open_time"]):
        try:
            df["open_time"] = pd.to_datetime(df["open_time"])
        except (ValueError, TypeError):
            valores = df["open_time"].astype(np.int64)
            unidade = "ms" if valores.iloc[0] > 10**12 else "s"
            df["open_time"] = pd.to_datetime(valores, unit=unidade)

    df = df.sort_values("open_time").reset_index(drop=True)
    return df


# ============================================================
# MAIN
# ============================================================
def main():
    ap = argparse.ArgumentParser(description="Inferência EventHorizon-Crypto (Transformer+BiLSTM)")
    ap.add_argument("--csv", required=True, help="CSV com OHLCV BTC/USDT em resolução de 1s")
    ap.add_argument("--checkpoint", required=True, help="Caminho do checkpoint .pt")
    ap.add_argument("--horizonte", default="0",
                     help="Índice do horizonte (0-9) ou 'todos'. Padrão: 0 (5s).")
    ap.add_argument("--max-batch", type=int, default=20000, help="Tamanho do chunk de inferência")
    ap.add_argument("--saida", default=None, help="Se informado, salva previsões de todas as linhas nesse CSV")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    if not os.path.exists(args.csv):
        print(f"❌ CSV não encontrado: {args.csv}")
        sys.exit(1)
    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint não encontrado: {args.checkpoint}")
        sys.exit(1)

    print(f"📂 Lendo CSV: {args.csv}")
    df = carregar_csv(args.csv)
    print(f"   {len(df):,} linhas | {df['open_time'].min()} → {df['open_time'].max()}")

    if len(df) <= INICIO_VALIDO + 5:
        print(f"❌ Poucas linhas ({len(df)}). São necessárias pelo menos ~{INICIO_VALIDO + 300} "
              f"para as janelas rolling ficarem estáveis.")
        sys.exit(1)

    print("🔧 Calculando features (14 colunas, mesma pipeline do treino)...")
    features = calcular_features_14(df)
    features = features[INICIO_VALIDO:]
    timestamps = df["open_time"].to_numpy()[INICIO_VALIDO:]
    print(f"   Features shape: {features.shape}")

    # ---- checkpoint: detecta n_entradas automaticamente ----
    ck = torch.load(args.checkpoint, map_location="cpu")
    state = ck["model_state_dict"] if "model_state_dict" in ck else ck
    n_entradas_ck = state["embedding.0.weight"].shape[1]

    if n_entradas_ck != features.shape[1]:
        print(f"❌ Incompatibilidade: o checkpoint espera {n_entradas_ck} features, "
              f"mas esta pipeline gera {features.shape[1]}.")
        print("   Esse checkpoint provavelmente foi treinado com a variante de features "
              "que inclui funding rate / open interest / long-short ratio (20 colunas). "
              "Ajuste a função de features ou aponte para o checkpoint de 14 features.")
        sys.exit(1)

    print(f"🧠 Instanciando MenteTorch(n_entradas={n_entradas_ck}) e carregando checkpoint...")
    mente = MenteTorch(id_agente=0, n_entradas=n_entradas_ck).to(device)
    ok = mente.carregar(args.checkpoint)
    if not ok:
        print("❌ Falha ao carregar o checkpoint.")
        sys.exit(1)
    print(f"✅ Checkpoint carregado (geração {mente.geracao}).")

    feats_t = torch.tensor(features, dtype=torch.float32, device=device)

    print("🔮 Rodando inferência...")
    preds = inferir_em_lotes(mente, feats_t, N_HORIZONTES, max_batch=args.max_batch, device=device)
    preds_np = preds.numpy()
    probs_np = torch.sigmoid(preds * 5.0).numpy()  # pseudo-probabilidade, mesma escala usada no treino (BCE)

    # ---- horizontes a reportar ----
    if args.horizonte.lower() == "todos":
        idxs = list(range(N_HORIZONTES))
    else:
        idxs = [int(args.horizonte)]
        if idxs[0] < 0 or idxs[0] >= N_HORIZONTES:
            print(f"❌ Horizonte inválido. Use 0-{N_HORIZONTES - 1} ou 'todos'.")
            sys.exit(1)

    ultima_linha = len(preds_np) - 1
    ultimo_ts = pd.Timestamp(timestamps[ultima_linha])
    print(f"\n📊 Previsão para a última barra disponível ({ultimo_ts}):")
    for i in idxs:
        h = HORIZONTES[i]
        score = preds_np[ultima_linha, i]
        prob = probs_np[ultima_linha, i]
        direcao = "🔼 SOBE" if score > 0 else "🔽 DESCE"
        print(f"   H{i} ({NOMES_HORIZONTE[h]:>5}) | score={score:+.4f} | "
              f"pseudo-prob={prob:.1%} | previsão: {direcao}")

    print("\n⚠️  Lembrete: este score não incorpora taxas, spread ou fill rate. "
          "Os testes de robustez do notebook mostram que o edge desaparece com taxa maker "
          "real (>0%). Use apenas para fins técnicos/portfólio.")

    if args.saida:
        print(f"\n💾 Salvando previsões de todas as linhas em: {args.saida}")
        colunas_saida = {"open_time": timestamps}
        for i in range(N_HORIZONTES):
            h = HORIZONTES[i]
            colunas_saida[f"score_H{i}_{NOMES_HORIZONTE[h]}"] = preds_np[:, i]
            colunas_saida[f"prob_H{i}_{NOMES_HORIZONTE[h]}"] = probs_np[:, i]
        pd.DataFrame(colunas_saida).to_csv(args.saida, index=False)
        print("   OK.")


if __name__ == "__main__":
    main()