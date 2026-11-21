"""Carregamento da Figura 1 e segmentação automática das três ROIs.

Responsável: Fellype.

Atenção (plano de trabalho): não depender apenas de coordenadas fixas de recorte.
A detecção deve ser automática (projeções, linhas de separação, contornos...).
"""

from dataclasses import dataclass
from pathlib import Path
from PIL import Image #biblioteca para manipulação de imagens
import numpy as np


@dataclass(frozen=True)
class BoundingBox: #classe para representar uma caixa delimitadora (Bounding Box) em uma imagem
    """Retângulo de recorte em coordenadas de pixel (intervalo semiaberto).

    A ROI corresponde a ``image[top:bottom, left:right]``.
    """

    top: int
    bottom: int
    left: int
    right: int


def load_image(path: str | Path) -> np.ndarray:
    """Carrega a imagem do disco e converte para tons de cinza.

    Returns:
        Imagem 2D float64 em [0, 1] (ver convenções em ``src/__init__.py``).

    TODO (Fellype): implementar.
        - Ler o arquivo (ex.: Pillow ``Image.open``) e converter para np.ndarray.
        - Chamar to_grayscale se a imagem for RGB/RGBA.
        - Normalizar para [0, 1].
        - Levantar FileNotFoundError com mensagem clara se o arquivo não existir.
    """
    path = Path(path)
    print(path)
    if not path.is_file():
        raise FileNotFoundError(f"O arquivo de imagem não foi encontrado no caminho: {path}")
    
    # 1. Ler o arquivo com Pillow e converter para numpy array (uint8 padrão)
    with Image.open(path) as img:
        img_array = np.array(img)
        
    # 2. Chamar to_grayscale se a imagem for RGB/RGBA ou se tiver dimensões extras
    gray_array = to_grayscale(img_array)
    
    # 3. Normalizar para o intervalo [0, 1] em float64
    normalized_array = gray_array.astype(np.float64) / 255.0
    
    return normalized_array


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Converte uma imagem RGB/RGBA (H, W, C) para tons de cinza (H, W).

    TODO (Fellype): implementar.
        - Se já for 2D, apenas retornar como float.
        - Descartar canal alfa (ou compor sobre fundo branco).
        - Usar luminância: 0.299 R + 0.587 G + 0.114 B.
    """

    # Se já for 2D (H, W), apenas retornar como float/tipo original
    if image.ndim == 2:
        return image.astype(np.float64)
    
    # Se for RGBA (H, W, 4), descartar o canal alfa pegando apenas os 3 primeiros canais (RGB)
    if image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
        
    # Se for RGB (H, W, 3), aplicar a fórmula de luminância ponderada
    if image.ndim == 3 and image.shape[2] >= 3:
        r = image[:, :, 0]
        g = image[:, :, 1]
        b = image[:, :, 2]
        
        # Fórmula padrão de luminância: 0.299 R + 0.587 G + 0.114 B
        grayscale = 0.299 * r + 0.587 * g + 0.114 * b
        return grayscale.astype(np.float64)
        
    raise ValueError(f"Formato de imagem inválido com dimensões: {image.shape}")


def horizontal_projection(binary: np.ndarray) -> np.ndarray:
    """Soma dos pixels de tinta em cada LINHA (perfil vertical da imagem).

    Returns:
        Vetor 1D de tamanho H.
    """
    
    # Como a imagem está binarizada com fundo claro (próximo de 1) 
    # e tinta escura (próxima de 0), ou invertida (tinta = 1, fundo = 0):
    # Vamos considerar que pixels de tinta são os valores diferentes do fundo (ou > threshold).
    # Se a binarização padrão considerar tinta como 1, somamos ao longo do eixo das colunas (axis=1).
    return np.sum(binary, axis=1)


def vertical_projection(binary: np.ndarray) -> np.ndarray:
    """Soma dos pixels de tinta em cada COLUNA (perfil horizontal da imagem).

    Returns:
        Vetor 1D de tamanho W.
    """
    # Soma ao longo do eixo das linhas (axis=0)
    return np.sum(binary, axis=0)

def find_plot_boxes(gray: np.ndarray) -> list[BoundingBox]:
    """Detecta automaticamente os retângulos completos dos três gráficos

    (incluindo eixos, grades, rótulos numéricos e legendas de cada painel),
    baseando-se na projeção horizontal para encontrar os separadores reais.
    
    Returns:
        Lista com exatamente 3 BoundingBox (na ordem em que aparecem na figura).
    """

    if gray.ndim != 2:
        raise ValueError(f"A entrada deve ser uma imagem 2D; recebido shape={gray.shape}")
    
    height, width = gray.shape

    # 1. Binarização para isolar a tinta dos gráficos e textos
    binary = gray < 0.85  
    h_proj = horizontal_projection(binary)

    # 2. Encontrar os vales profundos (espaços em branco entre os painéis e legendas)
    limiar_vales = np.percentile(h_proj, 8)
    is_vale = h_proj <= limiar_vales

    # 3. Mapear os blocos contínuos de conteúdo principal
    boxes_raw = []
    in_block = False
    start_y = 0

    for y in range(height):
        if not is_vale[y] and not in_block:
            in_block = True
            start_y = y
        elif is_vale[y] and in_block:
            in_block = False
            end_y = y
            # Filtro para ignorar ruídos ou linhas muito finas isoladas
            if (end_y - start_y) > (height * 0.05):
                boxes_raw.append((start_y, end_y))

    if in_block:
        end_y = height
        if (end_y - start_y) > (height * 0.05):
            boxes_raw.append((start_y, end_y))

    # 4. Selecionar e ordenar os 3 painéis principais de cima para baixo
    if len(boxes_raw) > 3:
        # Se encontrou blocos extras (como as letras isoladas ou rodapés), 
        # filtramos para pegar os 3 maiores blocos que correspondem aos painéis de áudio.
        boxes_raw = sorted(boxes_raw, key=lambda b: b[1] - b[0], reverse=True)[:3]
        boxes_raw = sorted(boxes_raw, key=lambda b: b[0])

    if len(boxes_raw) != 3:
        raise ValueError(f"Esperado exatamente 3 painéis, mas foram encontrados {len(boxes_raw)}.")

    # 5. Construção dos BoundingBoxes com ajuste inteligente de fronteira
    bounding_boxes = []
    
    for i, (top, bottom) in enumerate(boxes_raw):
        box_top = max(0, top - 2) # Margem superior segura para o eixo 75%
        
        # Para o limite inferior: 
        # Se houver um próximo painel abaixo, o limite inferior deve parar 
        # exatamente onde o eixo X termina e o espaço em branco intermediário começa.
        if i < len(boxes_raw) - 1:
            proximo_top = boxes_raw[i + 1][0]
            # Cortamos um pouco antes do topo do próximo bloco, garantindo 
            # que a letra (a)/(b) fique de fora ou cortada no limite inferior, 
            # preservando limpo todo o eixo X do painel atual.
            espaco_total = proximo_top - bottom
            box_bottom = bottom + int(espaco_total * 0.45) # 45% do espaço vazio garante o eixo X sem encostar na letra
        else:
            # Para o último painel (vsd), usamos uma margem proporcional segura baseada na altura dele
            altura_painel = bottom - top
            box_bottom = min(height, bottom + int(altura_painel * 0.08))

        bounding_boxes.append(BoundingBox(
            top=box_top,
            bottom=box_bottom,
            left=0,
            right=width
        ))

    return bounding_boxes

def crop(image: np.ndarray, box: BoundingBox) -> np.ndarray:
    """Recorta a imagem usando o BoundingBox.

    Returns:
        Novo array 2D (recorte da imagem).
    """
    # O fatiamento no NumPy é [inicio_y:fim_y, inicio_x:fim_x]
    # Usar .copy() garante que o recorte seja um novo array independente na memória
    return image[box.top:box.bottom, box.left:box.right].copy()


def segment_rois(gray: np.ndarray) -> dict[str, np.ndarray]:
    """Isola as três ROIs da Figura 1.

    Returns:
        Dicionário ``{"normal": roi, "still": roi, "vsd": roi}``.
    """
    # 1. Encontra as caixas delimitadoras dos três gráficos
    boxes = find_plot_boxes(gray)
    
    # 2. Garantir que as caixas estejam ordenadas de cima para baixo (pelo atributo top)
    # 1º topo -> normal, 2º meio -> still, 3º baixo -> vsd
    boxes_ordenadas = sorted(boxes, key=lambda b: b.top)
    
    if len(boxes_ordenadas) != 3:
        raise ValueError(f"Esperado exatamente 3 caixas, mas foram encontradas {len(boxes_ordenadas)}.")
    
    # Nomes definidos na ordem em que aparecem de cima para baixo na figura
    roi_names = ["normal", "still", "vsd"]
    
    # 3. Recortar cada ROI usando a função crop e associar ao seu respectivo nome
    segmented_dict = {}
    for name, box in zip(roi_names, boxes_ordenadas):
        segmented_dict[name] = crop(gray, box)
        
    return segmented_dict


def save_rois(rois: dict[str, np.ndarray], out_dir: str | Path) -> None:
    """Salva cada ROI como ``roi_<nome>.png`` (roi_normal.png, roi_still.png, roi_vsd.png).

    Args:
        rois: Dicionário contendo os nomes das ROIs e seus respectivos arrays NumPy.
        out_dir: Caminho para o diretório de destino onde as imagens serão salvas.
    """
    # Converte o diretório de saída para um objeto Path e garante que ele exista
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    for name, roi_array in rois.items():
        # Como os arrays estão normalizados em float64 [0, 1], 
        # multiplicamos por 255 e convertemos para uint8 para o Pillow salvar corretamente
        img_uint8 = (roi_array * 255).astype(np.uint8)
        
        # Cria a imagem a partir do array NumPy
        img = Image.fromarray(img_uint8)
        
        # Define o nome do arquivo no padrão exigido: roi_<nome>.png
        file_path = out_path / f"roi_{name}.png"
        
        # Salva o arquivo no disco
        img.save(file_path)

