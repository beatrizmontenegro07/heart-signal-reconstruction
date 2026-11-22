# heart-signal-reconstruction

Trabalho prático de **Introdução ao Processamento Digital de Imagens** (UFPB, 2026.2, Prof. Leonardo).

Reconstrução de sinais de áudio a partir dos traçados de sons cardíacos (Normal, Still e VSD) da Figura 1 do artigo indicado na especificação. O pipeline segmenta os gráficos, remove grade, eixos e textos, filtra com uma correlação 2D implementada do zero, extrai as curvas e exporta `normal.wav`, `still.wav` e `vsd.wav` (PCM 16 bits, mono, 5 kHz).

## Equipe

| Integrante | Módulos |
|---|---|
| Beatriz | `extraction.py` (extração e reamostragem), `visualization.py`, `main.py` (integração) |
| Fellype | `segmentation.py` (ROIs), `preprocessing.py` (remoção de grade, eixos e textos) |
| Georgiana | `correlation.py` (correlação 2D e filtros), `audio.py` (geração e exportação de áudio) |

Cada pessoa documenta e testa o próprio módulo.

## Estrutura

```
heart-signal-reconstruction/
├── data/
│   └── original/Figure1.png   # Figura 1 do artigo
├── docs/                      # plano de trabalho
├── src/
│   ├── config.py              # caminhos, fs, durações e escalas
│   ├── correlation.py
│   ├── segmentation.py
│   ├── preprocessing.py
│   ├── extraction.py
│   ├── audio.py
│   ├── visualization.py
│   └── main.py
├── outputs/
│   ├── images/                # imagens intermediárias para o relatório
│   └── audio/                 # normal.wav, still.wav, vsd.wav
├── tests/
├── report/                    # relatorio.pdf
├── requirements.txt
└── pytest.ini
```

## Pipeline

```
Figure1.png
  └─ segmentation.segment_rois ──► {normal, still, vsd}
       └─ preprocessing.clean_roi ──► imagem binária limpa + PlotAxes
            └─ extraction.extract_signal ──► (t, sinal) a 5 kHz
                 └─ audio.export_signal ──► <nome>.wav
```

## Convenções

- Imagem em cinza: `np.ndarray` 2D `float64` em [0, 1] (0 = preto).
- Imagem binária: `np.ndarray` 2D `bool`, `True` = pixel de tinta.
- Coordenadas `(y, x)` com origem no canto superior esquerdo (y cresce para baixo).
- Sinais: `np.ndarray` 1D `float64`.
- A correlação **não** pode usar `scipy.signal.correlate2d`, `cv2.filter2D` ou similares.

## Como rodar

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m src.main          # executa o pipeline completo
pytest                      # executa os testes
```

As imagens são geradas automaticamente com as funções de `visualization`:

```text
outputs/
├── audio/                         # normal.wav, still.wav, vsd.wav
│   └── repetidos/                 # cópias adicionais para escuta
└── images/
    ├── original.png               # entrada em tons de cinza
    ├── segmented/                 # ROIs salvas com save_image
    ├── processed/
    │   ├── binarized/
    │   ├── no_axes/
    │   ├── cleaned/
    │   └── comparisons/           # antes/depois de cada etapa de limpeza
    ├── extraction/                # filtro, máscara, comparativo, sobreposição e onda individual
    └── waveforms.png              # comparação dos sinais antes da normalização de áudio
```

A sobreposição reaproveita a curva já calculada, nas coordenadas da ROI original,
e mantém as lacunas anteriores à interpolação para conferência. A imagem filtrada
é exibida com tinta escura sobre fundo branco; essa inversão é apenas visual.

Os caminhos padrão estão em `src/config.py`. Use `python -m src.main --out outro_diretorio`
para salvar toda a execução em outro local. Ao chamar `extract_signal` diretamente,
informe `save_dir` para gerar as figuras; sem esse argumento, a função apenas
retorna o tempo e o sinal.


## Fluxo de trabalho

- Uma branch por integrante (`beatriz/...`, `fellype/...`, `georgiana/...`).
- Integrar na `main` somente com os testes do módulo passando.
- Rodar o pipeline completo regularmente, não só no final.
- Ao implementar uma função, apagar o `raise NotImplementedError` e o bloco `TODO` da docstring; ao terminar um módulo, remover o `pytestmark` de skip do teste correspondente.
