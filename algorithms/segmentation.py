import numpy as np

def segmentation(image):
    """
    Realiza a segmentação de uma imagem em tons de cinza através do fatiamento 
    por faixas de intensidade
    
    Basicamente pega cada pixel e mapeia ele para um novo valor baseado nas faixas
    definidas no enunciado do trabalho.
    
    Fontes: 
    - Gonzalez & Woods, Digital Image Processing, 4th Ed., Cap. 3 (Intensity Transformations) 
      e Cap. 10.3 (Thresholding).
    - Unioeste, Slide '9 - Discretização de Cores - Quantização' (Matheus Raffael Simon).
    """
    
    # Cria uma cópia da imagem em uint8, se por algum motivo o array já não estiver como inteirod e 8 bits
    img_segmentada = np.array(image, dtype=np.uint8).copy()
    
    
    #Aplicação da Tabela de Segmentação (Mapeamento de Intensidades):
        
    # Faixa 1: 0 a 50 -> assume 25
    img_segmentada[(image >= 0) & (image <= 50)] = 25
    
    # Faixa 2: 51 a 100 -> assume 75
    img_segmentada[(image >= 51) & (image <= 100)] = 75
    
    # Faixa 3: 101 a 150 -> assume 125
    img_segmentada[(image >= 101) & (image <= 150)] = 125
    
    # Faixa 4: 151 a 200 -> assume 175
    img_segmentada[(image >= 151) & (image <= 200)] = 175
    
    # Faixa 5: 201 a 255 -> assume 255 (maximo possivel)
    img_segmentada[(image >= 201) & (image <= 255)] = 255
    
    # 3. Retorno do resultado:
    # A saída é uma imagem com apenas 5 tons de cinza diferentes, conforme a tabela de faixas
    return img_segmentada