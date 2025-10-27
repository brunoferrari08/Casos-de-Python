
# pipeline com download por API + fallback local

import os
from typing import List, Optional, Tuple
import pandas as pd

# pastas
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
BRONZE = os.path.join(DATA_DIR, 'bronze')
SILVER = os.path.join(DATA_DIR, 'silver')
GOLD   = os.path.join(DATA_DIR, 'gold')

# arquivos locais (fallback)
PLACEHOLDER_MDH_CSV    = os.environ.get('PLACEHOLDER_MDH_CSV',    'mdhc.csv')
PLACEHOLDER_IPEA_CSV   = os.environ.get('PLACEHOLDER_IPEA_CSV',   'ipea.csv')
PLACEHOLDER_UNICEF_CSV = os.environ.get('PLACEHOLDER_UNICEF_CSV', 'unicef.csv')
PLACEHOLDER_OBS_CSV    = os.environ.get('PLACEHOLDER_OBS_CSV',    'obs_psr.csv')
PLACEHOLDER_CNES_CSV   = os.environ.get('PLACEHOLDER_CNES_CSV',   'cnes.csv')

# URLs diretas (coloque a URL real quando tiver)
URL_IBGE_MUNICIPIOS = os.environ.get('URL_IBGE_MUNICIPIOS', 'https://servicodados.ibge.gov.br/api/v1/localidades/municipios')
URL_MDH             = os.environ.get('URL_MDH')      # ex: https://.../mdh.csv
URL_IPEA            = os.environ.get('URL_IPEA')     # ex: https://.../ipea.csv
URL_UNICEF          = os.environ.get('URL_UNICEF')   # ex: https://.../unicef.csv
URL_OBS             = os.environ.get('URL_OBS')      # ex: https://.../obs_psr.csv
URL_CNES            = os.environ.get('URL_CNES')     # ex: https://.../cnes.csv

CHILD_MAX_AGE = 17

def ensure_dirs():
    os.makedirs(BRONZE, exist_ok=True)
    os.makedirs(SILVER, exist_ok=True)
    os.makedirs(GOLD, exist_ok=True)

def http_get(url: str, timeout: int = 30):
    import requests
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r

def fetch_to_df(url: Optional[str], local_fallback: Optional[str] = None) -> Tuple[Optional[pd.DataFrame], str]:
    # tenta baixar; se falhar, tenta arquivo local
    if url:
        try:
            r = http_get(url, timeout=60)
            ctype = r.headers.get('Content-Type', '')
            if 'application/json' in ctype or url.lower().endswith('.json'):
                js = r.json()
                df = pd.json_normalize(js)
                return df, 'api-json'
            else:
                from io import StringIO
                df = pd.read_csv(StringIO(r.text))
                return df, 'api-csv'
        except Exception as e:
            print(f"[WARN] Falha ao baixar: {url} -> {e}")
    if local_fallback and os.path.exists(local_fallback):
        try:
            df = pd.read_csv(local_fallback)
            return df, 'local-csv'
        except Exception as e:
            print(f"[WARN] Falha ao ler CSV local: {local_fallback} -> {e}")
    return None, 'none'

# Dados do IBGE
def ibge_municipios() -> pd.DataFrame:
    df, src = fetch_to_df(URL_IBGE_MUNICIPIOS, None)
    if df is None or df.empty:
        print('[ERRO] IBGE não disponível.')
        return pd.DataFrame(columns=['cod_mun','municipio','uf_sigla','uf_cod'])
    # deixa só colunas úteis
    if 'id' in df.columns and 'nome' in df.columns:
        rows = []
        for _, m in df.iterrows():
            uf_sigla = pd.NA
            uf_cod = pd.NA
            for col in df.columns:
                if col.endswith('UF.sigla') and pd.notna(m[col]):
                    uf_sigla = m[col]
                if col.endswith('UF.id') and pd.notna(m[col]):
                    uf_cod = m[col]
            rows.append({
                'cod_mun': int(m['id']),
                'municipio': str(m['nome']),
                'uf_sigla': uf_sigla,
                'uf_cod': uf_cod,
            })
        out = pd.DataFrame(rows)
    else:
        out = pd.DataFrame(columns=['cod_mun','municipio','uf_sigla','uf_cod'])
    try:
        out.to_parquet(os.path.join(SILVER, 'ibge_municipios.parquet'), index=False)
    except Exception:
        pass
    return out

# Ajustes de colunas e união com município/UF
def normalize_municipality(df: pd.DataFrame, ibge_ref: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ib = ibge_ref[['cod_mun','municipio','uf_sigla']].copy()
    df['cod_mun'] = pd.to_numeric(df.get('cod_mun'), errors='coerce').astype('Int64')
    ib['cod_mun'] = pd.to_numeric(ib['cod_mun'], errors='coerce').astype('Int64')
    df['cod_mun_str'] = df['cod_mun'].astype('string')
    ib['cod_mun_str'] = ib['cod_mun'].astype('string')
    merged = df.merge(
        ib[['cod_mun_str','municipio','uf_sigla']],
        on='cod_mun_str', how='left', suffixes=('', '_ibge')
    ).drop(columns=['cod_mun_str'], errors='ignore')
    merged['municipio'] = merged.get('municipio').fillna(merged.get('municipio_ibge'))
    merged['uf_sigla']  = merged.get('uf_sigla').fillna(merged.get('uf_sigla_ibge'))
    merged.drop(columns=['municipio_ibge','uf_sigla_ibge'], inplace=True, errors='ignore')
    return merged

# Ajusta colunas para ficarem iguais
def classify_child(df: pd.DataFrame, child_max_age: int = CHILD_MAX_AGE) -> pd.DataFrame:
    df = df.copy()
    if 'idade' not in df.columns:
        df['idade'] = pd.NA
    idade_num = pd.to_numeric(df['idade'], errors='coerce').fillna(-1)
    faixas = pd.cut(
        idade_num.where(idade_num >= 0, other=pd.NA).astype('float'),
        bins=[-0.5, 5, 11, 17, 120],
        labels=['0-5', '6-11', '12-17', '18+']
    )
    is_crianca = (idade_num >= 0) & (idade_num <= child_max_age)
    df['faixa'] = faixas
    df['is_crianca'] = is_crianca.fillna(False)
    return df

# Resumo de indicadores
def aggregate_child_indicators(df: pd.DataFrame, label: str) -> pd.DataFrame:
    df = df.copy()
    if 'is_crianca' not in df.columns:
        return pd.DataFrame()
    keys = [c for c in ('cod_mun','municipio','uf_sigla') if c in df.columns]
    if not keys:
        return pd.DataFrame()
    out = (
        df.groupby(keys, dropna=False)
          .agg(registros=('is_crianca','size'), criancas=('is_crianca','sum'))
          .reset_index()
    )
    out['fonte'] = label
    return out

# Dados do CNES
def cnes_pediatria_oferta(df_cnes: pd.DataFrame) -> pd.DataFrame:
    if df_cnes is None or df_cnes.empty:
        return pd.DataFrame(columns=['cod_mun','municipio','uf_sigla','cnes_estab_pediatria'])
    cols = [c for c in ('cod_mun','municipio','uf_sigla') if c in df_cnes.columns]
    if not cols:
        return pd.DataFrame(columns=['cod_mun','municipio','uf_sigla','cnes_estab_pediatria'])
    out = df_cnes.groupby(cols).size().reset_index(name='cnes_estab_pediatria')
    return out

# Execução principal
def main():
    ensure_dirs()

    print('=> IBGE')
    df_ibge = ibge_municipios()

    print('=> CNES')
    df_cnes, src_cnes = fetch_to_df(URL_CNES, PLACEHOLDER_CNES_CSV)
    if df_cnes is None:
        df_cnes = pd.DataFrame()

    consolidated: List[pd.DataFrame] = []

    print('=> MDHC')
    mdh, src_mdh = fetch_to_df(URL_MDH, PLACEHOLDER_MDH_CSV)
    if mdh is not None:
        mdh = classify_child(mdh)
        mdh = normalize_municipality(mdh, df_ibge)
        consolidated.append(aggregate_child_indicators(mdh, 'MDHC'))

    print('=> IPEA')
    ipea, src_ipea = fetch_to_df(URL_IPEA, PLACEHOLDER_IPEA_CSV)
    if ipea is not None:
        ipea = classify_child(ipea)
        ipea = normalize_municipality(ipea, df_ibge)
        consolidated.append(aggregate_child_indicators(ipea, 'IPEA'))

    print('=> UNICEF')
    unicef, src_unicef = fetch_to_df(URL_UNICEF, PLACEHOLDER_UNICEF_CSV)
    if unicef is not None:
        unicef = classify_child(unicef)
        unicef = normalize_municipality(unicef, df_ibge)
        consolidated.append(aggregate_child_indicators(unicef, 'UNICEF'))

    print('=> OBS PSR')
    obs, src_obs = fetch_to_df(URL_OBS, PLACEHOLDER_OBS_CSV)
    if obs is not None:
        obs = classify_child(obs)
        obs = normalize_municipality(obs, df_ibge)
        consolidated.append(aggregate_child_indicators(obs, 'OBS_PS_RUA'))

    if consolidated:
        indicators = pd.concat(consolidated, ignore_index=True)
        indicators.to_parquet(os.path.join(SILVER, 'indicadores_criancas_psr.parquet'), index=False)
        indicators.to_csv(os.path.join(SILVER, 'indicadores_criancas_psr.csv'), index=False, encoding='utf-8')
    else:
        indicators = pd.DataFrame(columns=['cod_mun','municipio','uf_sigla','registros','criancas','fonte'])

    cnes_oferta = cnes_pediatria_oferta(df_cnes)
    if not cnes_oferta.empty:
        cnes_oferta.to_parquet(os.path.join(SILVER, 'cnes_oferta_pediatria.parquet'), index=False)

    if not indicators.empty and not cnes_oferta.empty:
        join_keys = [k for k in ('cod_mun','municipio','uf_sigla') if k in indicators.columns and k in cnes_oferta.columns]
        gold = indicators.merge(cnes_oferta, on=join_keys, how='left')
    else:
        gold = indicators.copy()
        if 'cnes_estab_pediatria' not in gold.columns:
            gold['cnes_estab_pediatria'] = pd.NA

    if not gold.empty and 'registros' in gold.columns and 'criancas' in gold.columns:
        with pd.option_context('mode.use_inf_as_na', True):
            gold['perc_criancas'] = (gold['criancas'] / gold['registros']).round(4)

    gold.to_parquet(os.path.join(GOLD, 'painel_saude_infantil_conectada.parquet'), index=False)
    gold.to_csv(os.path.join(GOLD, 'painel_saude_infantil_conectada.csv'), index=False, encoding='utf-8')

    print('✅ Feito. Saídas em:')
    print(f'- Silver: {SILVER}')
    print(f'- Gold:   {GOLD}')

if __name__ == '__main__':
    main()
