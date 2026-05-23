import pandas as pd
import joblib
import numpy as np
import os


def prever_precos(caminho_arquivo_teste):
    """
    Função obrigatória para o corretor automático.

    Parâmetros:
        caminho_arquivo_teste (str): Caminho para o CSV de teste.

    Retorna:
        np.array: Predições de preços em dólares (sem coluna Id, mesma ordem do CSV).
    """
    # 1. Leitura
    df_teste = pd.read_csv(caminho_arquivo_teste)

    # 2. Preparação — espelha exatamente o treinamento.ipynb
    #    O modelo espera o dataframe completo (79 colunas); todo o pré-processamento
    #    (OrdinalEncoder, OneHotEncoder, StandardScaler, imputação) está embutido no Pipeline.
    X = df_teste.drop(columns=['Id', 'SalePrice'], errors='ignore').copy()
    X['MSSubClass'] = X['MSSubClass'].astype(str)  # é código de categoria, não número

    # 3. Carregamento do modelo
    #    Usa o diretório do próprio pipeline.py para localizar o .joblib,
    #    independente de onde o corretor chama o script.
    base_dir = os.path.dirname(os.path.abspath(__file__))
    caminho_modelo = os.path.join(base_dir, 'modelo_baseline.joblib')
    if not os.path.exists(caminho_modelo):
        raise FileNotFoundError(
            f"Modelo não encontrado em '{caminho_modelo}'. "
            "Certifique-se de que 'modelo_baseline.joblib' está na mesma pasta que pipeline.py."
        )
    modelo = joblib.load(caminho_modelo)

    # 4. Predição
    #    O Pipeline interno já aplica: ColumnTransformer → regressor → expm1 (log → dólares).
    #    Não é necessário aplicar expm1 manualmente aqui.
    predicoes = modelo.predict(X)

    # 5. Garante valores não-negativos (requisito do RMSLE)
    return np.clip(predicoes, a_min=0, a_max=None)


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    arquivo_teste = os.path.join(base_dir, 'teste_publico.csv')

    print("--- Validação Local do Pipeline ---")

    if not os.path.exists(arquivo_teste):
        print(f"[Aviso] '{arquivo_teste}' não encontrado.")
    else:
        try:
            resultados = prever_precos(arquivo_teste)
            print("Pipeline rodou sem erros.")
            print(f"Shape       : {resultados.shape}")
            print(f"Dtype       : {resultados.dtype}")
            print(f"Primeiros 5 : {resultados[:5].round(2)}")
            print(f"Min / Max   : ${resultados.min():,.0f} / ${resultados.max():,.0f}")
        except Exception as e:
            print(f"[ERRO] {e}")
