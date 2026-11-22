"""Filtragem, extração da curva e conversão pixel -> tempo/amplitude + reamostragem.

Responsável: Beatriz.

A filtragem espacial deve usar a correlação própria (src/correlation.py).
Lembrar: reamostrar para 5 kHz aumenta o número de amostras, mas não recupera
detalhes que não estavam na imagem.
"""

from pathlib import Path
import numpy as np

from src import correlation, visualization
from src.preprocessing import PlotAxes


def filter_image(
    clean: np.ndarray, *, sobel: bool = False
) -> np.ndarray:
    """Aplica suavização e realce de bordas na imagem limpa.

    Args:
        clean: imagem binária limpa (saída de preprocessing.clean_roi).
        sobel: se True, aplica Sobel após a suavização; se False, retorna
            apenas a imagem suavizada.

    Returns:
        Imagem float64 filtrada (mesmas dimensões).
    """
    
    #Converte para float para calculo na filtragem
    image = np.asarray(clean, dtype=np.float64)
    
    if image.ndim != 2 or image.size == 0:
        raise ValueError("clean deve ser uma imagem 2D não vazia")
    if not np.all((image == 0) | (image == 1)):
        raise ValueError("clean deve ser binária (0/1 ou bool, com True = tinta)")

    # True = tinta: o traçado fica com intensidade alta
    # Ajuda a reduzir ruído residual
    smoothed = correlation.smooth(image)

    # Sobel realça as duas bordas de um traçado espesso
    if sobel:
        return correlation.sobel_magnitude(smoothed)

    return smoothed


def threshold_curve(filtered: np.ndarray, threshold: float) -> np.ndarray:
    """Seleciona intensidades positivas maiores ou iguais ao limiar
    """
    
    image = np.asarray(filtered, dtype=np.float64)
    
    if image.ndim != 2 or image.size == 0:
        raise ValueError("filtered deve ser uma imagem 2D não vazia")
    if not np.all(np.isfinite(image)) or np.any(image < 0):
        raise ValueError("filtered deve conter intensidades finitas e não negativas")
    if (not np.isscalar(threshold) or not np.isfinite(threshold)
            or threshold < 0):
        raise ValueError("threshold deve ser um número finito não negativo")

    return (image >= threshold) & (image > 0)


def column_runs(column: np.ndarray) -> list[tuple[int, int]]:
    """Encontra os trechos contínuos de pixels ``True`` em uma coluna.

    Returns:
        Lista de (início, fim) inclusivos, de cima para baixo.

    """
    column = np.asarray(column)
    if column.ndim != 1:
        raise ValueError("column deve ser um vetor 1D")
    if not np.all((column == 0) | (column == 1)):
        raise ValueError("column deve ser binária (0/1 ou bool)")

    runs = []
    start = None
    for y, ink in enumerate(column):
        # Se for um pixel de tinta, marca o início 
        if ink and start is None:
            start = y
        elif not ink and start is not None:
            # Se não for um com tinta, ele salva o trecho contínuo (início até o pixel de tinta anterior)
            runs.append((start, y - 1))
            start = None

    # Se até o final da coluna for tinta, então salva do início até o final
    if start is not None:
        runs.append((start, column.size - 1))

    return runs


def trace_curve(
    binary: np.ndarray, filtered: np.ndarray
) -> np.ndarray:
    """Escolhe um trecho de curva por coluna e calcula sua posição vertical.

    Args:
        binary: imagem binária com o traçado.
        filtered: imagem suavizada em [0, 1], usada como peso na média vertical.

    Returns:
        Vetor 1D de tamanho W com o y (float) de cada coluna; ``np.nan`` onde não
        há curva.

    """
    binary = np.asarray(binary)
    
    if binary.ndim != 2 or binary.size == 0:
        raise ValueError("binary deve ser uma imagem 2D não vazia")
    if not np.all((binary == 0) | (binary == 1)):
        raise ValueError("binary deve ser binária (0/1 ou bool)")

    filtered = np.asarray(filtered, dtype=np.float64)
    if (filtered.shape != binary.shape or not np.all(np.isfinite(filtered))
            or np.any(filtered < 0) or np.any(filtered > 1)):
        raise ValueError("filtered deve ter o mesmo formato de binary e valores finitos em [0, 1]")

    y_per_column = np.full(binary.shape[1], np.nan, dtype=np.float64) #Cria um vetor com nan de tamanho de quantidade de colunas
    previous_y = None # ultima posição da curva encontrada

    for x in range(binary.shape[1]):
        runs = column_runs(binary[:, x]) #seleciona a coluna atual e pega os trechos de tinta dela
        if not runs: #coluna não tem tinta
            continue

        # Critério relativo: não elimina um traço fino se ele estiver sozinho.
        # Com vários trechos, ignora os muito menores que o maior candidato.
        max_length = max(end - start + 1 for start, end in runs)
        runs = [(start, end) for start, end in runs
                if end - start + 1 >= 0.25 * max_length]

        if previous_y is None:
            start, end = max(runs, key=lambda run: run[1] - run[0] + 1) #escolhe trecho com mais pixels
        else:
            start, end = min(runs, key=lambda run: (
                abs((run[0] + run[1]) / 2 - previous_y),  # calcula distancia do centro do trecho e o último y 
                -(run[1] - run[0] + 1), # se for igual, escolhe o trecho de mais pixels
            ))

        rows = np.arange(start, end + 1) #vetor com as posições das linhas nos trechos
        
        weights = filtered[start:end + 1, x] #pega as intensidades da imagem filtrada nessas mesmas linhas na coluna x
        
        if weights.sum() > 0:
            y = float(np.average(rows, weights=weights)) #calcula a média ponderada das posições (da mais importancia aos que possuem peso maior)
        else:
            y = (start + end) / 2

        y_per_column[x] = y #salva a posição encontrada na correspondencia de sua coluna
        previous_y = y #atualiza a referencia

    return y_per_column


def fill_gaps(
    y: np.ndarray, *, max_gap: int = 5, max_edge_gap: int = 2,
    min_valid_fraction: float = 0.8,
) -> np.ndarray:
    """Preenche apenas pequenas falhas por interpolação linear.
    """
    
    y = np.array(y, dtype=np.float64, copy=True)
    
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y deve ser um vetor 1D não vazio")
    if np.any(np.isinf(y)):
        raise ValueError("y não deve conter valores infinitos")

    for limit in (max_gap, max_edge_gap):
        if isinstance(limit, (bool, np.bool_)) or not isinstance(limit, (int, np.integer)) or limit < 0:
            raise ValueError("Os limites de lacunas devem ser inteiros não negativos")
    if not np.isfinite(min_valid_fraction) or not 0 <= min_valid_fraction <= 1:
        raise ValueError("min_valid_fraction deve estar entre 0 e 1")

    nan_values = np.isnan(y) #marca com False/True onde tem NaN
    
    valid_values = ~nan_values #marca posições que possuem valores validos
    
    if not np.any(valid_values):
        raise ValueError("y deve conter pelo menos um ponto válido para interpolar")

    n_filled = int(np.count_nonzero(nan_values)) #conta quantos elementos são NaN
    
    if n_filled:
        if np.count_nonzero(valid_values) < 2:
            raise ValueError("São necessários pelo menos dois pontos válidos para interpolar")
        if np.mean(valid_values) < min_valid_fraction:
            raise ValueError("número de colunas válidas abaixo do limite mínimo definido")
        for start, end in column_runs(nan_values):
            at_edge = start == 0 or end == y.size - 1
            limit = max_edge_gap if at_edge else max_gap
            if end - start + 1 > limit:
                raise ValueError("Lacuna muito grande para interpolar")
            
        columns = np.arange(y.size) #indices da coluna
        # interpola internamente e repete as bordas fora do intervalo
        y[nan_values] = np.interp(columns[nan_values], columns[valid_values], y[valid_values])

    return y


def pixels_to_time(x: np.ndarray, x0: int, x1: int, duration_s: float) -> np.ndarray:
    """Mapeia colunas para tempo: t(x) = ((x - x0) / (x1 - x0)) * T.
    """
    
    if x1 <= x0:
        raise ValueError("x1 deve ser maior que x0")
    if not np.isfinite(duration_s):
        raise ValueError("duration_s deve ser finita")
    if duration_s <= 0:
        raise ValueError("duration_s deve ser positiva")

    return ((x - x0) / (x1 - x0)) * duration_s


def pixels_to_amplitude(
    y: np.ndarray, y0: int, y1: int, a_min: float, a_max: float
) -> np.ndarray:
    """Mapeia linhas para amplitude (invertendo o eixo y):

    A(y) = Amax - ((y - y0) / (y1 - y0)) * (Amax - Amin)
    """
    
    if y1 <= y0:
        raise ValueError("y1 deve ser maior que y0")
    if not np.isfinite(a_min):
        raise ValueError("a_min deve ser finita")
    if not np.isfinite(a_max):
        raise ValueError("a_max deve ser finita")
    if a_max <= a_min:
        raise ValueError("a_max deve ser maior que a_min")

    return a_max - ((y - y0) / (y1 - y0)) * (a_max - a_min)


def resample_uniform(
    t: np.ndarray, a: np.ndarray, duration_s: float, fs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Reamostra o sinal em instantes uniformes t_n = n / fs.

    Args:
        t: instantes (s) das amostras extraídas (crescentes).
        a: amplitudes correspondentes.
        duration_s: duração T do sinal.
        fs: frequência de amostragem desejada (5000 Hz).

    Returns:
        (t_uniforme, a_uniforme), com N = round(T * fs) amostras.

    Usa interpolação linear e exige que os tempos originais cubram todos os
    instantes de saída, evitando repetir amplitudes fora do intervalo conhecido.
    """

    t = np.asarray(t, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    
    if t.ndim != 1 or a.ndim != 1:
        raise ValueError("t e a devem ser vetores 1D")
    if t.size != a.size:
        raise ValueError("t e a devem ter o mesmo tamanho")
    if t.size < 2:
        raise ValueError("t e a devem conter pelo menos dois pontos")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(a)):
        raise ValueError("t e a devem conter apenas valores finitos")
    if np.any(np.diff(t) <= 0):
        raise ValueError("Os tempos devem ser estritamente crescentes")
    if isinstance(fs, (bool, np.bool_)) or not isinstance(fs, (int, np.integer)) or fs <= 0:
        raise ValueError("fs deve ser uma frequência inteira positiva")
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s deve ser positiva e finita")

    n_samples = round(duration_s * fs)
    if n_samples < 1:
        raise ValueError("A duração e a frequência devem gerar pelo menos uma amostra")

    t_uniform = np.arange(n_samples) / fs
    
    # Pequena tolerância apenas para arredondamentos de ponto flutuante.
    tolerance = 8 * np.finfo(np.float64).eps * max(1.0, duration_s)
    
    if t[0] > tolerance or t[-1] < t_uniform[-1] - tolerance:
        raise ValueError("Os tempos de entrada devem cobrir os instantes de saída")
    a_uniform = np.interp(t_uniform, t, a)
    
    return t_uniform, a_uniform


def extract_signal(
    clean: np.ndarray,
    axes: PlotAxes,
    duration_s: float,
    amplitude_range: tuple[float, float],
    fs: int,
    *,
    threshold: float = 0.25,
    max_gap: int = 5,
    max_edge_gap: int = 2,
    name: str = "signal",
    save_dir: str | Path | None = None,
    roi_gray: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Executa a extração completa de uma ROI limpa.

    Returns:
        (t, sinal) reamostrados em ``fs``.
    """
    clean = np.asarray(clean)
    
    if clean.ndim != 2 or clean.size == 0:
        raise ValueError("clean deve ser uma imagem 2D não vazia")
    if roi_gray is not None:
        roi_gray = np.asarray(roi_gray)
        if roi_gray.shape != clean.shape:
            raise ValueError("roi_gray deve ter as mesmas dimensões de clean")
    if not (0 <= axes.x0 < axes.x1 < clean.shape[1]):
        raise ValueError("axes.x0 e axes.x1 devem delimitar colunas válidas da imagem")
    if not (0 <= axes.y0 < axes.y1 < clean.shape[0]):
        raise ValueError("axes.y0 e axes.y1 devem delimitar linhas válidas da imagem")

    x = np.arange(axes.x0, axes.x1 + 1, dtype=np.float64) # vetor com as colunas do gráfico
    t = pixels_to_time(x, axes.x0, axes.x1, duration_s) # converte cada coluna em tempo

    plot = clean[axes.y0:axes.y1 + 1, axes.x0:axes.x1 + 1] #recorta antes de filtrar para evitar residuos
    filtered = filter_image(plot)
    binary = plot.astype(bool) & threshold_curve(filtered, threshold=threshold)
    y_raw = trace_curve(binary, filtered=filtered)
    y = fill_gaps(y_raw, max_gap=max_gap, max_edge_gap=max_edge_gap)

    # Converte coordenadas locais de volta para as posições na imagem original
    y = y + axes.y0
    a_min, a_max = amplitude_range
    amplitude = pixels_to_amplitude(y, axes.y0, axes.y1, a_min, a_max) #converte as posições verticais em amplitudes

    t_uniform, signal = resample_uniform(t, amplitude, duration_s, fs)

    if save_dir is not None:
        output_dir = Path(save_dir)
        # Inverte apenas para exibição: tinta escura sobre fundo branco.
        visualization.save_image(1.0 - filtered, output_dir / f"{name}_filtered.png")
        visualization.save_image(binary, output_dir / f"{name}_mask.png")
        visualization.save_before_after(
            plot.astype(bool), 1.0 - filtered,
            output_dir / f"{name}_filter_comparison.png",
            title=f"{name}: suavização Gaussiana",
        )

        # Usa a curva já calculada, antes do preenchimento das falhas
        # Corrige a origem do recorte para desenhar sobre a ROI completa
        y_per_column = np.full(clean.shape[1], np.nan, dtype=np.float64)
        y_per_column[axes.x0:axes.x1 + 1] = y_raw + axes.y0
        visualization.plot_signal_over_roi(
            roi_gray if roi_gray is not None else clean,
            y_per_column, output_dir / f"{name}_curve_overlay.png",
        )
        visualization.plot_waveforms(
            {name: (t_uniform, signal)}, output_dir / f"{name}_waveform.png",
        )

    return t_uniform, signal
