import numpy as np
from collections import deque

def object_counter(binary_image, min_area=50):
    """
    Conta a quantidade de objetos (pixels 255) em uma imagem binária

    Decidiu-se utilizar uma busca em largura, daí sempre que encontra um pixel de objeto (0), 
    inicia-se uma busca para marcar todos os pixels conectados a ele como visitados, e incrementa-se o contador de objetos
    Assim, cada vez que encontra um novo pixel de objeto não visitado, é contado como um novo objeto

    Similar ao algoritmo Flood Fill, mas ao invés de preencher a região,
    marcamos os pixels como visitados
    
    Teoria e Pseudocódigo Disponível na pagina da Wikipedia do Flood Fill:
    https://en.wikipedia.org/wiki/Flood_fill
    
    Recebe o vetor com a imagem binária (após aplicação do Otsu) e percorre ela para contar quantos objetos distintos existem
    Retorna a quantidade de objetos encontrados
    
    """
    if binary_image is None:
        return 0
        
    height, width = binary_image.shape
    
    # Matriz de mesmo tamanho da imagem para marcar os pixels já visitados, e tipo booleano
    visited = np.zeros((height, width), dtype=bool)
    object_count = 0
    
    # Verificamos os 8 vizinhos (incluindo diagonais) do pixel
    # é uma lista de tuplas (dy, dx) representando o deslocamento em y e x
    neighbors = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
    
    # Percorre cada pixel da imagem
    for y in range(height):
        for x in range(width):
            
            # se encontrar um pixel objeto não visitado, inicia a busca para marcar todos os pixels conectados a ele
            if binary_image[y, x] == 255 and not visited[y, x]:

                #Contagem de pixels do objeto (tem que ter um minimo, pra evitar ruidos)
                this_object_pixels = 0
                
                # Armazena as coordenadas desse pixel numa lista (deque) para processar seus vizinhos
                # (coordenadas numa tupla (y,x))
                # Essa lista vai armazenar os pixels que ainda precisam ser processados na busca em largura
                queue = deque([(y, x)])

                visited[y, x] = True
                
                # Enquanto houver pixels para processar na lista...
                while queue:
                    
                    # Remove o pixel da frente da lista para processar (armazena suas coords em cy cx)
                    cy, cx = queue.popleft()

                    # Incrementa a contagem de pixels do objeto atual
                    this_object_pixels += 1
                    
                    # Verifica todos os 8 vizinhos desse pixel
                    for dy, dx in neighbors:
                        
                        # Calcula as coordenadas do vizinho (somando +1, -1 etc no x e no y)
                        ny, nx = cy + dy, cx + dx
                        
                        # Se o vizinho for alcançável (0 <= nxy < height)
                        if 0 <= ny < height and 0 <= nx < width:
                            # e se o pixel for um objeto não visitado
                            if binary_image[ny, nx] == 255 and not visited[ny, nx]:
                                
                                #marca ele como visitado, e adiciona ele na lista para processar depois
                                visited[ny, nx] = True
                                queue.append((ny, nx))
 
                
                # Depois do while, so conta se o o objeto tiver um tamanho valido (min_area)
                if this_object_pixels > min_area:
                    object_count += 1
                    
    # Retorna a contafem final de objetos encontrados
    return object_count