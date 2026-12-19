# Ramo 3D para Hanni 🩷

Abre `index.html` desde un servidor (GitHub Pages o `python3 -m http.server`); no funciona con doble clic porque el navegador bloquea la carga de archivos locales.

- `ramo.bin` / `ramo.json`: nube de puntos 3D del ramo (generada con `generar_puntos.py` a partir de `flores.jpg`).
- `musica.mp3`: la canción.
- `three.module.min.js` y `OrbitControls.js`: three.js incluido localmente, no depende de internet para funcionar (solo la tipografía usa Google Fonts, con respaldo).

Para regenerar el ramo con otra foto: reemplaza `flores.jpg` y corre `python3 generar_puntos.py` (necesita numpy, scipy y pillow).
