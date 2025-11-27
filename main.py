import cv2
import matplotlib.pyplot as plt

def correlacionar_imagens_redbull():
    arquivo_img1 = 'redbull-bull.jpg'
    arquivo_img2 = 'redbull-bull-selfie.jpeg'
    arquivo_saida = 'resultado_redbull_matches.jpg'

    img1 = cv2.imread(arquivo_img1, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(arquivo_img2, cv2.IMREAD_GRAYSCALE)

    if img1 is None or img2 is None:
        print(f"Erro: Verifique se '{arquivo_img1}' e '{arquivo_img2}' estão na pasta do script.")
        return

    orb = cv2.ORB_create(nfeatures=1000)

    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    if des1 is None or des2 is None:
        print("Aviso: Não foram encontrados pontos de interesse suficientes em uma das imagens.")
        return

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)

    matches = sorted(matches, key=lambda x: x.distance)

    img_matches = cv2.drawMatches(img1, kp1, img2, kp2, matches[:30], None, flags=2)

    cv2.imwrite(arquivo_saida, img_matches)
    print(f"Processamento concluído. Imagem salva como: {arquivo_saida}")

    plt.figure(figsize=(16, 8))
    plt.imshow(img_matches)
    plt.title(f'Correspondência: {arquivo_img1} vs {arquivo_img2}')
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    correlacionar_imagens_redbull()