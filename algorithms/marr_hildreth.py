import numpy as np

def convolve(image, kernel):
    """
    Função auxiliar para realizar a convolução espacial 2D
    Aplica o kernel LoG na imagem
    
    Recebe a imagem e o kernel, retorna uma imagem
        
    """
    
    # Obtém dimensões da imagem
    img_h, img_w = image.shape
    k_h, k_w = kernel.shape
    
    # Define um padding para que o kernel possa ser aplicado em todos os pixels da imagem original (ate nas bordas)
    pad_h = k_h // 2
    pad_w = k_w // 2
    
    # Aplica o padding nas bodas da imagem, preenchendo com zeros (constant)
    padded_image = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)
    
    # Cria uma imagem vazia, mesmo tamanho da imagem original, com o tipo floar pra evitar overflow
    output = np.zeros_like(image, dtype=np.float64)
    
    # Loop de convolução / deslização da máscara sobre a imagem
    # itera sobre cada pixel da imagem original
    for y in range(img_h):
        for x in range(img_w):
            
            # Recorte da região de interesse / vizinhança do pixel nos slides
            # ou seja, ele pega uma região da imagem do mesmo tamanho do kernel, de xy ate xkh ykh
            roi = padded_image[y:y+k_h, x:x+k_w]
            
            # Multiplica cada pixel da região de interesse pelo valor correspondente do kernel, e soma tudo
            output[y, x] = np.sum(roi * kernel)
            
    return output

def marr_hildreth(image, sigma=1.0):
    """
    Implementação do Detector de Bordas de Marr-Hildreth.
    
    3 passos:
        1. Filtrar a imagem com uma Gaussiana passa-baixa (suavização).
        2. Calcular o Laplaciano da imagem usando uma mascara, ontendo-se a imagem do LoG.
        3. Encontrar os cruzamentos por zero na imagem do LoG.
    
    Fontes:
    - Digital Image Processing Fourth Edition (Gonzalez & Woods, Cap. 3)
    - https://vincmazet.github.io/bip/detection/edges.html (Repositório explicando o algoritmo, e comparando ele com o canny)
    - Materiais da Disciplina 
    
    Recebe como parâmetro:
        image: Imagem em greyscale a ser processada
        sigma (float): Desvio padrão da Gaussiana (controla o desvio padrão / nível de suavização).
                       Valores maiores detectam bordas mais grossas e ignoram detalhes finos.
    
    Retorna a imagem processada como um np.array
    
    """
    
    
    # ======== PASSO 1: Geração do Kernel Laplaciano da Gaussiana (LoG) ========
    # Segundo o livro do Gonzalez, o tamanho do kernel deve ser pelo menos 6 * sigma
    # para capturar a maior parte da distribuição gaussiana.
    n = int(np.ceil(6 * sigma))
    if n % 2 == 0: 
        n += 1  # Garante tamanho ímpar para ter pixel central
    
    # Cria a matriz do kernel vazia
    log_kernel = np.zeros((n, n), dtype=np.float64)
    
    # Calcula o centro da matriz para ser o ponto (0,0)
    center = n // 2 
    
    # Constante da fórmula para evitar recalcular
    sigma2 = sigma ** 2
    sigma4 = sigma ** 4
    
    # Varre cada posição da matriz para calcular o valor do LoG
    for i in range(n):
        for j in range(n):
            # Converte índices da matriz (i, j) para coordenadas cartesianas (x, y)
            # Se n=5, center=2. Quando j=0, x = -2. Quando j=2, x = 0.
            y = i - center
            x = j - center
            
            # Distancia radial do quadrado do pixel atual em relação ao centro
            r2 = x**2 + y**2 
            
            # LoG(r) = - [ (r2 - 2σ2) / σ⁴ ] * exp( -r2 / 2σ2 )=
            # Define a curvatura do filtro. Quanto mais próximo do centro, tente mais ao negativo, fazendo aquelas funções malucas dos slides
            term1 = (r2 - 2 * sigma2) / sigma4
            # Quanto mais longe do centro, mais próximo do 0, daí por isso que sigmas altos aumentam a suavidade
            term2 = np.exp(-r2 / (2 * sigma2))
            
            # Dai armazena esses dois valores na posixao xy do kernel
            log_kernel[i, j] = term1 * term2

    # "Normalização"
    # Soma todos os valores do log kernel, e calcula a media dos seus valores
    soma_kernel = np.sum(log_kernel)
    media_kernel = soma_kernel / (n * n)
    
    # Subtrai a média de cada elemento do kernel
    for i in range(n):
        for j in range(n):
            log_kernel[i, j] -= media_kernel
    
    
    # ======== PASSO 2: Convolução da Imagem com o Kernel LoG ========
    # Filtra a imagem. O resultado é uma imagem onde as bordas são as transições de positivo para negativo.
    image_log = convolve(image, log_kernel)
    
    
    # ======== PASSO 3: Detecção de Cruzamentos por Zero (Zero Crossings) ========
    # Gonzalez, "as bordas estão localizadas onde a segunda derivada cruza o eixo zero".
    
    #Pega as dimentsoes da imagem
    height, width = image.shape
    # Cria uma imagem vazia para marcar os cruzamentos por zero, do mesmo tamanho da imagem original
    zero_crossing_image = np.zeros_like(image, dtype=np.uint8)
    
    # Evita ruídos pequenos, definindo um limiar mínimo para considerar um cruzamento por zero relevante
    # O livro fala que o ideal é usar uma porcentagem do valor máximo do gradiente
    threshold = np.max(np.abs(image_log)) * 0.04
    
    
    # Itera sobre os pixels da imagem, evitando as bordas
    # Analisa 4 direções: Horizontal, Vertical e duas Diagonais.
    for i in range(1, height - 1):
        for j in range(1, width - 1):
            
            # Extrai a vizinhança 3x3 ao redor do pixel atual na imagem do LoG
            patch = image_log[i-1:i+2, j-1:j+2]
            
            # Diferença de sinal Horizontal (Esquerda vs Direita)
            diff_h = patch[1,0] * patch[1,2] < 0
            
            # Diferença de sinal Vertical (Cima vs Baixo)
            diff_v = patch[0,1] * patch[2,1] < 0
            
            # Diferença de sinal Diagonal 1 (sup. esq vs inf. dir)
            diff_d1 = patch[0,0] * patch[2,2] < 0
            
            # Diferença de sinal Diagonal 2 (Sup dir vs Inf esq)
            diff_d2 = patch[0,2] * patch[2,0] < 0
            
            # Verifica se houve cruzamento e se a magnitude da variação é relevante
            is_zero_crossing = False
            
            # Nao sei so tem as formulas no livro
            # mas vai verificando se houve cruzamento por zero em alguma direção
            if diff_h and np.abs(patch[1,0] - patch[1,2]) > threshold:
                is_zero_crossing = True
            elif diff_v and np.abs(patch[0,1] - patch[2,1]) > threshold:
                is_zero_crossing = True
            elif diff_d1 and np.abs(patch[0,0] - patch[2,2]) > threshold:
                is_zero_crossing = True
            elif diff_d2 and np.abs(patch[0,2] - patch[2,0]) > threshold:
                is_zero_crossing = True
                
            if is_zero_crossing:
                zero_crossing_image[i, j] = 255
                
    return zero_crossing_image