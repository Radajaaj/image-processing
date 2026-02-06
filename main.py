import sys
from PyQt6.QtWidgets import QApplication
from ui.main_window import MainWindow

def main(): 
    # Coisas do PyQt6, cria a aplicação, define a janela, e renderiza ela
    app = QApplication(sys.argv)
    # A lógica de tudo é definida na classe da janela
    window = MainWindow()   
    window.show()
    sys.exit(app.exec())

if __name__ == '__main__':
    main()