from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                              QPushButton, QLabel, QListWidget, QFileDialog, 
                              QMessageBox, QSplitter, QGridLayout)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap, QImage
import numpy as np
from PIL import Image

from algorithms.figure_counter import object_counter
from algorithms.marr_hildreth import marr_hildreth
from algorithms.canny import canny
from algorithms.otsu import otsu
from algorithms.watershed import watershed
from algorithms.freeman_chain import freeman_chain
from algorithms.box_filter import box_filter
from algorithms.segmentation import segmentation

class MainWindow(QMainWindow):
    # Biblioteca gráfica utilizada: PyQt6
    # Documentação: https://doc.qt.io/qtforpython-6/index.html
    # As imagens são convertidas para arrays do numpy para facilitar o processamento
    #   e depois são convertidas em um formatoq ue o PyQt6 consegue exibir graficamente
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Processamento de Imagens Digitais")
        self.setGeometry(100, 100, 1400, 800)
        
        #variáveis para armazenar as imagens
        self.current_image = None           # Imagem original em greyscale
        self.processed_images = []         # Imagem processada pelo algtirmo selecionado pelo user
        
        self.init_ui()
        
    def init_ui(self):
        # se fosse para comparar o PyQt6 com HTML, cada Widget seria uma div 
        # Widget central
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # QHBox divide os widgets em colunas (horiozontal), QVBox em linhas (vertical)
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)
        
        
        # PAINEL ESQUERDA: onde o user seleciona qual algoritmo usar
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        left_panel.setLayout(left_layout)
        left_panel.setMaximumWidth(250)

        title_label = QLabel("Selecione o Algoritmo:")
        title_label.setStyleSheet("font-weight: bold; font-size: 14px; padding: 10px;") # Tipo um css
        left_layout.addWidget(title_label)
        
        # Lista de algoritmos selecionáveis
        self.algorithm_list = QListWidget()
        self.algorithm_list.addItems([
            "Filtro Box",
            "Segmentação",
            "Método de Otsu",
            "Calcular Quantidade de Objetos",
            "Marr-Hildreth",
            "Canny",
            "Cadeia de Freeman",
            "Watershed",
        ])
        self.algorithm_list.setCurrentRow(0)    # Seleciona o Box filter por padrão
        left_layout.addWidget(self.algorithm_list)
        
        main_layout.addWidget(left_panel)
        
        # PAINEL CENTRAL: user seleciona a imagem e visualiza o resultado
        center_panel = QWidget()
        center_layout = QVBoxLayout()
        center_panel.setLayout(center_layout)
        
        # Botões de controle
        button_layout = QHBoxLayout()
        
        self.load_button = QPushButton("Carregar Imagem")
        self.load_button.setStyleSheet("padding: 10px; font-size: 12px;")
        self.load_button.clicked.connect(self.load_image)
        button_layout.addWidget(self.load_button)
        
        self.process_button = QPushButton("Processar Imagem")
        self.process_button.setStyleSheet("padding: 10px; font-size: 12px;")
        self.process_button.clicked.connect(self.process_image)
        self.process_button.setEnabled(False)
        button_layout.addWidget(self.process_button)
        
        center_layout.addLayout(button_layout)
        
        # Coiso que exibe as imagens
        image_container = QSplitter(Qt.Orientation.Horizontal)
        
        # Imagem original
        original_panel = QWidget()
        original_layout = QVBoxLayout()
        original_panel.setLayout(original_layout)
        
        original_title = QLabel("Imagem Original") # Qlabel é um widget genérico, que pode ser usado para mostrar imagens
        original_title.setStyleSheet("font-weight: bold; font-size: 13px;")
        original_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        original_layout.addWidget(original_title)
        
        self.original_image_label = QLabel()
        self.original_image_label.setStyleSheet("border: 2px solid #ccc; background-color: #f5f5f5;")
        self.original_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.original_image_label.setMinimumSize(400, 400)
        self.original_image_label.setText("Nenhuma imagem carregada")
        original_layout.addWidget(self.original_image_label)
        
        image_container.addWidget(original_panel) # Dai adiciona o painel da imagem original na esquerda
        
        # Imagem processada
        processed_panel = QWidget()
        processed_layout = QVBoxLayout()
        processed_panel.setLayout(processed_layout)
        
        processed_title = QLabel("Resultados do Processamento")
        processed_title.setStyleSheet("font-weight: bold; font-size: 13px;")
        processed_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        processed_layout.addWidget(processed_title)
        
        
        grid_widget = QWidget()
        self.processed_grid = QGridLayout(grid_widget)
        self.processed_labels = [] # Lista para acessar os labels depois
        
        # Criam 4 labels e os coloca no Grid
        for i in range(4):
            label = QLabel()
            label.setStyleSheet("border: 2px solid #ccc; background-color: #f5f5f5;")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setMinimumSize(300, 300) # Tamanho um pouco menor para caberem 4
            self.processed_grid.addWidget(label, i // 2, i % 2)
            self.processed_labels.append(label)
            
        processed_layout.addWidget(grid_widget)
        image_container.addWidget(processed_panel)
        
        
        #self.processed_image_label = QLabel() 
        #self.processed_image_label.setStyleSheet("border: 2px solid #ccc; background-color: #f5f5f5;")
        #self.processed_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        #self.processed_image_label.setMinimumSize(400, 400)
        #self.processed_image_label.setText("Aguardando processamento")
        #processed_layout.addWidget(self.processed_image_label)
        #
        image_container.addWidget(processed_panel)  # adiciona o painel da imagem processada na direita
        
        center_layout.addWidget(image_container) # Adiciona o painel de imagens em baixo dos botões
        
        main_layout.addWidget(center_panel) # E termina adicionando o painel de central na direita do layout principal
        
        
    def load_image(self):
        """
            Função responsável por abrir o explorador de arquivos para selecionar a imagem
            Utiliza principalmente a biblioteca Pillow (PIL)
            https://pillow.readthedocs.io/en/stable/
        
        """
        
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Selecionar Imagem", # Nome do dialog
            "", # Diretório aonde ele abre o explorador de arquivos
            "Imagens (*.png *.jpg *.jpeg *.bmp *.tiff)" # extensões de aceitos
        )
        
        if file_path:
            try:
                # Carregar imagem usando a biblioteca PIL
                # o PIL vai ler a imagem e converter pra um formato que o PyQt6 consiga exibir
                # Tudo isso abaixo foi feito conforme a documentação do PIL:
                # https://pillow.readthedocs.io/en/stable/reference/Image.html
                pil_image = Image.open(file_path)
                
                # Converter para greyscale (convert('L'))
                # convert('L') converte a imagem para tons de cinza
                # A biblioteca pil isa a transformada "ITU-R 601-2 luma"
                    # L = R * 299/1000 + G * 587/1000 + B * 114/1000
                # Tambem usa o algoritmo de Floyd-Steinberg para manter a precisão do nível de luminosidade original da imagem
                pil_image = pil_image.convert('L')
                
                # Converte para um array do numpy (recomandado pela documentação do PIL), e bem mais fácil de trabalhar
                # cada nó do array vai ser um pixel, com valor de intensidade de cinza entre 0 e 255.
                self.current_image = np.array(pil_image)
                
                # Função que exibe o array numpy como uma imagem dentro do widget da esquerda 
                self.display_image(self.current_image, self.original_image_label)
                
                # Se existir, ele remove as imagens processadas anteriores
                #self.processed_image_label.clear()
                #self.processed_image_label.setText("Aguardando processamento")
                
                self.processed_labels[0].clear()
                self.processed_labels[0].setText("Aguardando processamento")
                self.processed_labels[1].clear()
                self.processed_labels[1].setText("Aguardando processamento")
                self.processed_labels[2].clear()
                self.processed_labels[2].setText("Aguardando processamento")
                self.processed_labels[3].clear()
                self.processed_labels[3].setText("Aguardando processamento")
                
                
                self.processed_images = [None] * 4 # limpa a variavel
                
                # Habilitar botão de processar imagem
                self.process_button.setEnabled(True)
                
            # Caso genérico de erro
            except Exception as e:
                QMessageBox.critical(self, "Erro", f"Erro ao carregar imagem: {str(e)}")
    
    
    def display_image(self, image_array, label):
        """
            Exibe um array do numpy como imagem dentro do QLabel enviado pelo parâmetro
            Utiliza principalmente as classes QImage e QPixmap do PyQt6 
                para converter o array em um formato que possa ser renderizado dentro do QLabel
            https://doc.qt.io/qtforpython-6/PySide6/QtGui/QImage.html
            https://doc.qt.io/qtforpython-6.5/PySide6/QtGui/QPixmap.html
        
        """
        
        # Remove valores fora do intervalo [0, 255] e converte para uint8 se necessário
        # Primeiro ele checa se o array é do tipo inteiro, e se os valores estao dentro do intervalo
        if image_array.dtype != np.uint8 or image_array.max() > 255 or image_array.min() < 0:
            # Se não, ele normaliza os valores para o intervalo [0, 255] e converte para uint8
            image_array = np.clip(image_array, 0, 255).astype(np.uint8)
        
        # Pega as dimensões da matriz da imagem, em pixels (cada nó do array é um pixel)
        height, width = image_array.shape
        bytes_per_line = width
        
        # Converter para QImage, que pode ser renderizado dentro do QLabel
        # Passa o array, as dimensões, o n° de bytes por linha (1 byte por pixel, 0-255), e o formato da imagem (grayscale)
        q_image = QImage(image_array.data, width, height, bytes_per_line, QImage.Format.Format_Grayscale8)
        
        # Converter a imagem para QPixmap e redimensiona mantendo proporção
        # Qpixmap supostamente é mais otimizado para ser exibido na tela
            # enquanto o QImage é melhor para manipulação da imagem
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(
            label.width() - 10, 
            label.height() - 10, 
            Qt.AspectRatioMode.KeepAspectRatio, 
            Qt.TransformationMode.SmoothTransformation
        )
        
        label.setPixmap(scaled_pixmap) # Exibe a imagem processada dentro do QLabel enviado pelo parâmetro
    
    
    def process_image(self):
        """
            Chama o algoritmo selecionado pelo user na lista
            e depois exibe o resultado no painel da direita
            
        """
        
        # Se por algum motivo bugar e o usuario conseguir clicar em processar sem ter carregado uma imagem
        if self.current_image is None:
            QMessageBox.warning(self, "Aviso", "Nenhuma imagem carregada!")
            return
        
        # Pega o algoritmo selecionado na lista da esquerda
        selected_algorithm = self.algorithm_list.currentItem().text()
        
        try:
            # Chama o algoritmo apropriado
            if selected_algorithm == "Filtro Box":
                #self.processed_image = box_filter(self.current_image)
                
                # Garante que todos os 4 labels estejam visíveis
                for label in self.processed_labels:
                    label.show()

                # Aqui da pra escolher os tamanhos dos filtros box
                self.processed_images = []
                sizes = [2, 5, 7, 20]
                
                # Loop para processar e exibir cada tamanho
                for i, size in enumerate(sizes):
                    res = box_filter(self.current_image, size)  # Aplica o filtro para cada um dos tamanhos do kernel
                    self.processed_images.append(res)
                    
                    self.display_image(res, self.processed_labels[i])
                    self.processed_labels[i].setToolTip(f"Filtro Box {size}x{size}")
                
            else:
                # Esconde os labels extras se o box nao estiver seleconado (índices 1, 2 e 3)
                for i in range(1, 4):
                    self.processed_labels[i].hide()
                    
                # Garante que o primeiro label esteja visível
                self.processed_labels[0].show()
                self.processed_labels[0].setToolTip("Resultado")
                
                if selected_algorithm == "Marr-Hildreth":
                    self.processed_images[0] = marr_hildreth(self.current_image)

                elif selected_algorithm == "Canny":
                    self.processed_images[0] = canny(self.current_image)

                elif selected_algorithm == "Método de Otsu":
                    self.processed_images[0] = otsu(self.current_image)
                    self.processed_images[0] = np.where(self.processed_images[0] == 255, 0, 255).astype(np.uint8)
                    
                elif selected_algorithm == "Calcular Quantidade de Objetos":
                    print("Calculando quantidade de objetos...")
                    
                    self.processed_images[0] = otsu(self.current_image)
                    
                    self.processed_images[0] = np.where(self.processed_images[0] == 255, 0, 255).astype(np.uint8)
                    
                    # Quantidade minima de pixels pra ser um objeto novo (nesse caso, tem que ter ao menos 0.5% dos pixeis totais)
                    min_area = int(self.processed_images[0].size * 0.005)
                    
                    print("Quantidade de objetos na imagem: ", object_counter(self.processed_images[0], min_area))
                    
    
                elif selected_algorithm == "Watershed":
                    self.processed_images[0] = watershed(self.current_image)

                elif selected_algorithm == "Cadeia de Freeman":
                    self.processed_images[0] = freeman_chain(self.current_image)

                elif selected_algorithm == "Segmentação":
                    self.processed_images[0] = segmentation(self.current_image)


                # Exibe o resultado na direita
                self.display_image(self.processed_images[0], self.processed_labels[0])
            
        # Caso de erro genérico
        except Exception as e:
            QMessageBox.critical(self, "Erro", f"Erro ao processar imagem: {str(e)}")