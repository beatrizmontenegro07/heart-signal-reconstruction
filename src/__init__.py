"""Pacote do pipeline de reconstrução de sinais cardíacos a partir da Figura 1.

Convenções adotadas em todos os módulos (combinadas na integração):

- Imagem em tons de cinza: ``np.ndarray`` 2D, ``dtype=float64``, valores em [0, 1]
  (0 = preto, 1 = branco).
- Imagem binária: ``np.ndarray`` 2D, ``dtype=bool``, ``True`` = pixel de "tinta"
  (elemento desenhado: curva, grade, texto...), ``False`` = fundo.
- Coordenadas: ``(linha, coluna)`` = ``(y, x)``, origem no canto superior esquerdo.
  O eixo y cresce para baixo.
- Sinal: ``np.ndarray`` 1D, ``dtype=float64``.
- Nomes das ROIs: ``"normal"``, ``"still"`` e ``"vsd"`` (ver ``config.ROI_NAMES``).
"""
