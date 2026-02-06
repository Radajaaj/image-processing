import numpy as np

def otsu(image):
    """
    Implementação do Método de Otsu para limiarização
    
    "O método de Otsu usa a função densidade de probabilidadepara determinar um limiar ótimo que maximize a variância entre as classes."
    
    O algoritmo busca encontrar um limiar 'k' que maximiza a diferença entre o plano de fundo e os objetos 
    A variância entre classes é definida como σB²(k) = P1(k) * P2(k) * [m1(k) - m2(k)]², onde P são as 
    probabilidades acumuladas e m são as médias das classes.
    
    Fontes: 
    - Gonzalez & Woods, Digital Image Processing, 4th Ed., Cap. 10.3.3, pág. 748.
    - Unioeste, Slide '13 - Segmentação de Imagens', pág. 63 (Matheus Raffael Simon).
    - https://en.wikipedia.org/wiki/Otsu%27s_method (Página da Wikipedia com explicações e pseudocódigo)
    """

    # 1. Pega as dimensões e calcula o histograma da imagem, que vai ser usado para calcular as probabilidade e média das classes.
    height, width = image.shape
    total_pixels = height * width
    
    # Cria o histograma (contagem de pixels para cada tom de 0 a 255)
    # O numpy retorna um array de 256 posições, onde cada posição i contém a quantidade de pixels com intensidade i
    histogram, _ = np.histogram(image, bins=256, range=(0, 256))
    print(histogram)
    
    # 2. Inicializa variaveis
    # variaveis para armazenar a variância máxima e o melhor limiar encontrado
    max_variance = 0.0
    best_threshold = 0
    
    # variaveis auxiliares usadas no varrimaneto do histograma
    current_background_weight = 0   # quantidade total de pixels de fndo (wb). É o peso da classe do fundo
    current_background_sum = 0      # é a soma das intensidades (valor pixel * quantidade) do fundo 
                                        # usado para calcular a média do fundo (mb): soma / wb
    
    # 3. Calcula a soma total das intensidades de todos os pixels (m_G * total_pixels)
    # np.sum vai somar o valor de cada intensidade pela sua frequencia no histograma
    total_intensity_sum = np.sum(np.arange(256) * histogram)
    
    # 4. Iterar sobre todos os possíveis limiares (0 a 255)
    # A cada iteração, o algoritmo considera que o limiar é k, e calcula as probabilidades e médias das classes
    # limiar é o valor que separa as classes (fundo e objeto). Os menores que k são fundo, maiores que k são objeto
    # as probabilidades são as frações de pixels em cada classe
    # as médias das classes são as médias ponderadas das intensidades em cada classe
    
    for k in range(256):
        # Peso do fundo (wb) acumulado até o tom k
        # Vai acumulando a quantidade de pixels do fundo a cada iteração
        current_background_weight += histogram[k]
        
        # o peso dos objeto (wf) é o restante dos pixels na imagem
        current_foreground_weight = total_pixels - current_background_weight
        
        # Evita divisão por zero se uma das classes estiver vazia
        if current_background_weight == 0:
            continue
        if current_foreground_weight == 0:
            break   # Se não tem mais pixels sobrando, então para a iteração
            
            
        # Soma das intensidades do fundo
        current_background_sum += k * histogram[k] # somamos a intensidade do k atual pela quantidade de pixels com essa intensidade (histogram[k])
        
        
        # Cálcula as médias de cada classe (peso total da classe / sua qtdade de pixels)
        # mb = média do fundo, mf = média do objeto
        mean_background = current_background_sum / current_background_weight
        mean_foreground = (total_intensity_sum - current_background_sum) / current_foreground_weight
        
        # 5. Cálculo da Variância Entre-Classes
        # σB²(k) = wb * wf * (mb - mf)²
        between_class_variance = (current_background_weight * current_foreground_weight * (mean_background - mean_foreground) ** 2)
        
        # 6. Daí como o objetivo é encontrar a marior variância entre classes, tem esse if para atualizar o melhor limiar encontrado
        if between_class_variance > max_variance:
            max_variance = between_class_variance
            best_threshold = k
            
    # 7. Dai o limiar encontrado se torna o valor de corte / segmentação da imagem:
        # O que está acima do limiar é considerado objeto (255) e o que está abaixo é considerado fundo (0)
    result = np.zeros_like(image)           # cria uma imagem nova com apenas 0s (fundo), mesmo tamanho da original
    
    result[image > best_threshold] = 255    # para cada pixel da original maior que o limiar, 
                                            # coloca 255 (objeto) no pixel equivalente da imagem resultado
    
    print(f"Limiar de Otsu calculado: {best_threshold}")
    
    return result