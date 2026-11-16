"""Correlação 2D implementada do zero e máscaras (kernels) de filtragem.

Responsável: Georgiana.

Restrições da especificação:
- Correlação NÃO normalizada, no domínio espacial.
- Zero padding nas bordas; a saída tem as MESMAS dimensões da entrada.
- PROIBIDO usar funções prontas (scipy.signal.correlate2d, cv2.filter2D,
  scipy.ndimage.correlate, np.correlate etc.). NumPy pode ser usado para
  criar/acessar matrizes.
- Correlação NÃO inverte o kernel (diferente da convolução).
"""

import numpy as np


def zero_pad(image: np.ndarray, pad_rows: int, pad_cols: int) -> np.ndarray:
    """Adiciona bordas de zeros ao redor da imagem.

    Args:
        image: matriz 2D (H, W).
        pad_rows: quantidade de linhas de zeros acima E abaixo.
        pad_cols: quantidade de colunas de zeros à esquerda E à direita.

    Returns:
        Matriz (H + 2*pad_rows, W + 2*pad_cols) com a imagem original no centro.

    TODO (Georgiana): implementar.
        - Criar uma matriz de zeros com o novo tamanho (mesmo dtype float).
        - Copiar a imagem original para a região central.
        - Não usar np.pad (implementar manualmente para documentar no relatório).
    """
    raise NotImplementedError("zero_pad ainda não foi implementada")


def correlate2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Correlação 2D não normalizada com zero padding.

    g(x, y) = sum_s sum_t  h(s, t) * f(x + s, y + t)

    Args:
        image: imagem 2D (H, W), qualquer dtype numérico.
        kernel: máscara 2D (m, n). Suportar dimensões ímpares (3x3, 5x5, 3x5...).

    Returns:
        Matriz float64 (H, W), mesmas dimensões da imagem de entrada.

    TODO (Georgiana): implementar.
        - Validar entradas (2D; kernel com dimensões ímpares -> levantar ValueError
          caso contrário, ou documentar como o centro é escolhido).
        - Calcular pad_rows = m // 2 e pad_cols = n // 2 e chamar zero_pad.
        - Percorrer cada pixel (y, x) da saída com laços.
        - Para cada posição, extrair a vizinhança do tamanho do kernel na imagem
          com padding, multiplicar elemento a elemento pelo kernel (SEM inverter)
          e somar.
        - Armazenar o resultado em out[y, x].
        - (Opcional) depois de validado, otimizar a versão com laços somente sobre
          o kernel, acumulando fatias deslocadas da imagem; manter a versão
          ingênua para comparação nos testes.
    """
    raise NotImplementedError("correlate2d ainda não foi implementada")


def gaussian_kernel_3x3() -> np.ndarray:
    """Retorna o kernel Gaussiano 3x3 do plano de trabalho.

    Valor esperado: 1/16 * [[1, 2, 1], [2, 4, 2], [1, 2, 1]]

    TODO (Georgiana): implementar e garantir que a soma dos pesos seja 1.
        (Opcional) generalizar para gaussian_kernel(size, sigma).
    """
    raise NotImplementedError("gaussian_kernel_3x3 ainda não foi implementada")


def sobel_kernels() -> tuple[np.ndarray, np.ndarray]:
    """Retorna os kernels de Sobel (Sx, Sy).

    Sx (variações horizontais -> bordas verticais):
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    Sy (variações verticais -> bordas horizontais):
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]

    TODO (Georgiana): implementar.
    """
    raise NotImplementedError("sobel_kernels ainda não foi implementada")


def smooth(image: np.ndarray) -> np.ndarray:
    """Suaviza a imagem com o kernel Gaussiano usando correlate2d.

    TODO (Georgiana): implementar usando correlate2d(image, gaussian_kernel_3x3()).
    """
    raise NotImplementedError("smooth ainda não foi implementada")


def sobel_magnitude(image: np.ndarray) -> np.ndarray:
    """Magnitude do gradiente de Sobel: sqrt(Gx^2 + Gy^2).

    Returns:
        Matriz float64 (H, W) com a magnitude do gradiente.

    TODO (Georgiana): implementar.
        - Gx = correlate2d(image, Sx); Gy = correlate2d(image, Sy).
        - Combinar em magnitude. (Opcional) retornar também Gx e Gy, ou a direção,
          se for útil para a extração da curva.
    """
    raise NotImplementedError("sobel_magnitude ainda não foi implementada")
