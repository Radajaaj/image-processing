import numpy as np

def apply_box_filter(image, kernel_size=3):
    """
    Função genérica que aplica o filtro Box de tamanho 'kernel_size'.
    O filtro box é um filtro de média onde todos os coeficientes são iguais a 1 / (m * n).
    
    Itera por cada pixel da imagem, define a vizinhança (kernel) ao redor dele, e calcula a média dos pixels nessa vizinhança
    
    Fontes:
    Digital Image Processing Fourth Edition (Gonzalez & Woods, Cap. 3)
    
    """
    # Garante que o kernel seja ímpar (para ter um pixel central)
    if kernel_size % 2 == 0:
        kernel_size += 1
        print(f"Aviso: Tamanho do kernel ajustado para {kernel_size} (ímpar mais próximo).")
    
    # 1. Obtem dimensões da imagem (altura e largura)
    height, width = image.shape
    
    # 2. Cria uma imagem de saída vazia (com zeros) com o mesmo tamanho da original
    # Usa float64 para evitar overflow durante a soma dos pixels (antes estava em int de 8 bytes)
    result = np.zeros((height, width), dtype=np.float64)
    
    # 3. Define a borda (pad) na imagem original
    # Para um filtro n x n, a borda é (n-1) / 2, segundo o livro do Gonzalez
    # Isso evita que o kernel tente ler pixels fora da imagem, e evita uma borda preta esquisita em imagens menores
    offset = kernel_size // 2
    padded_image = np.pad(image, pad_width=offset, mode='edge')
    
    
    # 4. Normalização: O valor que multiplica a soma dos pixels (1/n^2 pois o kernel é quadrado)
    weight = 1.0 / (kernel_size * kernel_size)
    
    # 5. Percorre a imagem pixel a pixel
    for y in range(height):
        for x in range(width):
            
            # 6. Define a vizinhança
            # Extrai a janela da imagem original que está sob o kernel.
            # Método do numpy, ele pega região que vai de x, y ate x+kernel_size, y+kernel_size, e retorna numa matriz
            neighborhood = padded_image[y : y + kernel_size, 
                                        x : x + kernel_size]
            
            # 7. Calcula a Média (Soma de todos os pixels da vizinhança * peso)
            # R = (1/mn) * sum(intensidades)
            pixel_sum = np.sum(neighborhood)
            result[y, x] = pixel_sum * weight # Armazena a soma * peso no pixel da saida
            
    # Retornam o resultado convertido de volta para uint8 (0-255)
    return result.astype(np.uint8)

def box_filter(image, kernel_size):
    """
    Recebe um array numpy em grayscale e retorna o resultado do filtro box aplicado
    
    """
    
    print(f"Aplicando Filtro Box {kernel_size}x{kernel_size} conforme Gonzalez & Woods...")
    
    return apply_box_filter(image, kernel_size)