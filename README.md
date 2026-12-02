# Gemelo digital RGB-D del laboratorio

Universidad de Cuenca · Ingeniería en Telecomunicaciones. El flujo captura con Kinect v1, registra vistas RGB-D y exporta geometría métrica para preparar un modelo de propagación WiFi.

## Instalación

Usa Python de 64 bits. Las dependencias directas están fijadas en `requirements.txt`. Ejecuta desde `kinect_lab_scan`.

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pytest -q
```

Si `py -3.12` no reconoce una instalación por usuario, sustituye la primera línea por esta ruta, si existe.

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
```

En Linux, usa `python3 -m venv .venv` y `.venv/bin/python` para los modos sintético y replay. La captura incluida utiliza Windows PowerShell y el SDK de Microsoft. En el equipo de desarrollo, Windows detectó el Kinect por USB y el SDK 1.8 lo enumeró como conectado.

## Conexión y captura real

1. Instala el [SDK Kinect para Windows 1.8](https://www.microsoft.com/en-us/download/details.aspx?id=40278) si tu equipo carece de él. Conecta el adaptador de corriente/USB del Kinect de Xbox 360 a la fuente y a un puerto USB del equipo.
2. Cierra aplicaciones que estén usando la cámara. Inicia la captura desde un escritorio con OpenCV. Pulsa **S** o **espacio** para guardar y **Q** o **Esc** para salir.
3. Monta el sensor en un trípode y espera un par de segundos antes de guardar. Mantén quietos la cámara y los objetos mientras se adquieren los cinco pares. `--average` indica el número de pares por pose para el filtro temporal.
4. Rota o desplaza el sensor con aproximadamente **60–70 % de solapamiento**. Incluye esquinas, mesas y equipos con estructura en cada vista. Evita vidrio, metal pulido, pantallas apagadas y luz solar directa. Captura explícitamente piso, techo, paredes opuestas y obstáculos. Regresa a una vista inicial para facilitar el cierre de lazo.
5. Mide y anota al menos una referencia con flexómetro, como el ancho de una puerta. Compara la distancia entre esos mismos puntos de la nube con la medida física. Repite la comparación en más de una dirección si vas a inferir dimensiones para simulación.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m src capture laboratorio --average 5
& $py -m src all laboratorio --simulation
& $py -m src visualize laboratorio
```

`all laboratorio --source kinect --simulation` captura y procesa en una sola ejecución. El nombre de una captura nueva debe ser único. Para un diagnóstico sin abrir una ventana, usa `capture prueba_usb --auto --count 1 --average 5`.

Para repetir el barrido vertical motorizado desde una base fija, usa una sesión nueva. El Kinect toma tres posiciones, espera entre movimientos e intenta volver a la inclinación de partida al terminar.

\`\`\`powershell
& $py -m src capture barrido_02 --vertical-sweep --average 5
& $py -m src reconstruct barrido_02 --method rgbd
\`\`\`

## Escaneo de habitación por estaciones

Con Windows y el SDK Kinect 1.8, ejecuta desde el directorio del proyecto:

```powershell
python -m src.scan_estaciones --yaw-paso 15 --tilts -15 0 15 --pares 5 --asentamiento 3
```

La estación 0 empieza automáticamente. El motor se coloca debajo del primer tilt y recorre los ángulos de menor a mayor. Mantén quieta la base durante el barrido. El puente deja al menos 1,1 s entre cambios y espera 20 s después de 15 cambios seguidos, como indica el límite del SDK. Se aplica el tiempo de asentamiento después del preposicionamiento y de cada tilt. El manifiesto guarda el yaw nominal, el tilt pedido y el real, la hora y la calibración; se avisa si su diferencia supera 2°.

Al terminar una estación, gira a mano **15° en sentido antihorario visto desde arriba** y pulsa Enter. Conserva el centro de giro. Si escribes `cerrar`, el programa espera que vuelvas a la posición y orientación iniciales y captures una estación adicional a yaw nominal 0°. Escribe `fin` para terminar sin una captura de cierre. Puedes dar nombre a la sesión con `--sesion nombre` y repetir la reconstrucción con `python -m src.scan_estaciones --replay nombre`.

El ICP parte del tilt real entre vistas de una estación y del yaw nominal entre estaciones. El grafo ajusta ambos, usa FPFH+RANSAC como respaldo entre estaciones vecinas y guarda las aristas y sus motivos en `registro_pares.json`. Los valores `stations.warn_translation_m` y `stations.warn_rotation_deg` marcan aristas que se apartan de la pose inicial. `estaciones.json` incluye componentes, capturas omitidas, error de cierre cuando ambas estaciones están conectadas, medianas y p95 entre estaciones vecinas y el espesor sobre una región excluida del registro. Las separaciones usan vecinos en ambos sentidos hasta 150 mm y se acompañan del número de muestras. La nube y la malla del TSDF se generan con las capturas conectadas de la componente principal. Abre `output/<sesión>/visor_3d.html` para verla. Si el ajuste pinhole todavía es provisional, así aparecerá en los informes.

## Prueba sin sensor y reproducción

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OMP_NUM_THREADS = "4"
& $py -m src all ensayo --source synthetic --simulation
& $py -m src all ensayo_odo --source synthetic --method rgbd --simulation
& $py -m src capture copia --source replay --input-session ensayo
& $py -m src reconstruct copia --method fpfh
& $py -m src geometry copia --simulation
```

Para una prueba de principio a fin con visor en el navegador, usa un nombre de sesión nuevo.

```powershell
& $py -m src all demostracion --source synthetic --method rgbd --simulation
& $py -m src.web_viewer demostracion --voxel-mm 10
Invoke-Item .\output\demostracion\visor_3d.html
```

La escena sintética mide **4,40 × 4,00 × 2,60 m**. Incluye cajas, textura y una trayectoria con retorno. Su pose de referencia queda en el manifiesto para validación. El registro se estima a partir de las imágenes y las nubes.

## Calibración y registro

- Cada entrada en `data/raw/<sesión>/metadata.json` identifica la profundidad axial en mm, el PNG RGB y, en las nuevas capturas Kinect, las matrices `xyz_m` y `color_valid`. El [CoordinateMapper](https://learn.microsoft.com/en-us/previous-versions/windows/kinect-1.8/jj663779%28v%3Dieb.10%29) calcula color y XYZ por píxel. La nube descarta posiciones no finitas y muestras sin color válido, y conserva el negro real. Las sesiones antiguas siguen usando los intrínsecos archivados y emiten un aviso en el replay. Para obtener XYZ del SDK y una máscara RGB para una sesión antigua hace falta recapturarla.
- `depth.temporal_reject_mm` (60 por defecto) define qué muestras apoyan la mediana inferior. Se conserva esa profundidad observada con el XYZ y el RGB de la misma muestra cuando tiene apoyo de más de la mitad de las mediciones válidas. `depth.spatial_median_mm` (40) y `depth.edge_gradient_mm` (100) rechazan muestras aisladas con escaso soporte alrededor. Ambos filtros espaciales admiten `0` para desactivar su criterio y preservan los huecos de profundidad.
- La profundidad se recorta de **500 a 4000 mm**. Cero representa falta de medición. El valor 2047 es un centinela en el flujo de disparidad cruda de ciertos backends. En el flujo métrico del SDK, 2047 mm es una distancia válida. Si tu fuente métrica importada reserva ese número, configura `depth.invalid_mm: [0, 2047]`. Convierte la disparidad a milímetros antes de construir un manifiesto replay.
- Para usar una calibración RGB-D propia, copia `config.yaml`, configura `capture.depth_intrinsic` con los parámetros medidos a 640×480 y marca `capture.depth_intrinsic_verified: true`. Para sustituir también el mapeo RGB, añade `capture.color_registration` con `rgb_intrinsic` (width, height, fx, fy, cx, cy), `rotation_depth_to_rgb` (matriz 3×3), `translation_depth_to_rgb_m` (vector de 3 componentes) y, opcionalmente, `rgb_distortion` en el orden OpenCV. Pasa `--config calibracion.yaml` antes del subcomando. Con capturas SDK sin pinhole verificado, `--method rgbd` registra con ICP desde la pose previa.
- El método principal usa FPFH + RANSAC para inicializar el registro sin una pose previa precisa y después refina por ICP punto a plano y con color. En tomas consecutivas con movimiento pequeño y textura distinguible, `--method rgbd` usa odometría RGB-D como inicialización. Ambos métodos registran fitness, RMSE, matriz origen → destino y aceptación. El grafo evalúa cierres de lazo y optimiza las poses globales. [Registro multivista](https://www.open3d.org/docs/0.19.0/tutorial/pipelines/multiway_registration.html) · [Odometría RGB-D](https://www.open3d.org/docs/0.19.0/tutorial/pipelines/rgbd_odometry.html)
- La fusión conserva metros. La geometría usa el piso como Z=0, paredes dominantes para orientar los ejes y planos opuestos para medir dimensiones. El informe identifica cuándo una dimensión proviene de la extensión observada. Para mejorar la estimación, pon el Kinect aproximadamente nivelado en la primera vista o ajusta `geometry.up_hint_camera` al vector hacia arriba en esa cámara.

## Medición de profundidad con Kinect v1

Ejecuta desde el directorio del proyecto. Para la prueba con sensor, deja fija la cámara y apunta a un borde delante de un fondo que esté dentro del rango configurado.

```powershell
& .\.venv\Scripts\python.exe -m src.benchmark_depth --source synthetic
& .\.venv\Scripts\python.exe -m src.benchmark_depth --source kinect --batches 10
```

El informe JSON compara las profundidades inventadas por el promedio anterior con las del filtro sobre los mismos pares. En Kinect también mide el tiempo de lectura, filtro y proyección, los puntos exportables, los píxeles sin color válido y la diferencia entre Z del SDK y la profundidad axial. Para comprobar la escala en X e Y y la alineación de color, reconstruye y abre una sesión nueva con una referencia métrica y un borde de alto contraste.

## Verificar y guardar el pinhole de profundidad

El ajuste usa los rayos XYZ del SDK en la cuadrícula de profundidad de 640×480. El SDK sigue registrando el color en esa misma cuadrícula. Un tablero rígido con distancias medidas sirve para comprobar de forma independiente la escala y la relación RGB-depth. Si el pinhole no reproduce el mapeo del SDK o hay errores sistemáticos en los bordes, calibra con un tablero observado por la cámara **IR/de profundidad**, modela la distorsión y rectifica ambos canales a una cuadrícula común antes de validar otra vez. Una calibración en el RGB ya registrado no mide directamente los intrínsecos del IR.

1. Con `-m src capture calib_depth --average 5`, toma al menos tres vistas fijas de la misma unidad sin override de color. Varía la distancia y la ubicación del tablero entre capturas. Deja una vista con profundidad válida en al menos la mitad de cada eje para el ajuste.
2. Reserva al menos dos vistas para validar. Mide una distancia horizontal y otra vertical, idealmente una cerca del centro y otra hacia un extremo. Anota cada par de píxeles `[u,v]` sobre el mapa de profundidad y los mismos dos puntos sobre el PNG RGB registrado, a resolución nativa y con origen arriba a la izquierda. Usa rasgos físicos localizables en ambas imágenes con profundidad válida, como esquinas de un relieve visible. Los números de abajo son solo un ejemplo del formato para `referencias.json`.

```json
[
  {"frame": 1, "depth_uv": [[120, 180], [290, 180]], "rgb_uv": [[121, 180], [291, 180]], "length_mm": 400},
  {"frame": 2, "depth_uv": [[410, 190], [410, 330]], "rgb_uv": [[410, 191], [410, 331]], "length_mm": 350}
]
```

```powershell
& .\.venv\Scripts\python.exe -m src.calibrate_depth fit data/raw/calib_depth referencias.json --write-config kinect-verificado.yaml
& .\.venv\Scripts\python.exe -m src --config kinect-verificado.yaml capture recinto_calibrado
& .\.venv\Scripts\python.exe -m src --config kinect-verificado.yaml reconstruct recinto_calibrado
& .\.venv\Scripts\python.exe -m src.calibrate_depth historical data/raw/barrido_vertical output/barrido_vertical/reporte.json --compare-config kinect-verificado.yaml
```

Los límites predeterminados son 1 px en el percentil 95 de reproyección por vista reservada, 2 % de error en cada distancia y 3 px de desfase RGB por punto. Son criterios de aceptación ajustables con las opciones de `fit`. El comando crea un YAML nuevo solo si se cumplen todos los criterios. Las capturas hechas con ese YAML guardan el mismo pinhole en su manifiesto para la proyección, la odometría y la unión de barridos. La comparación histórica conserva las poses del informe y mide separación sobre celdas comunes del plano dominante. Para ver el efecto conjunto de la calibración y el registro, ejecuta también `historical` sobre una recaptura comparable y su informe nuevo.

## Archivos generados

En `output/<sesión>/` quedan:

| Archivo | Contenido |
| --- | --- |
| `nube_global.ply`, `nube_global.pcd` | Nube RGB extraída del TSDF en el marco de la primera captura |
| `nube_piso.ply`, `nube_piso.pcd` | Nube alineada al recinto, con Z hacia arriba |
| `malla_tsdf.ply` | Malla extraída del mismo volumen que la nube global |
| `malla.obj`, `malla.ply` | Malla orientada al recinto cuando se ejecuta `geometry` |
| `geometria.json` | Piso, techo, paredes, obstáculos planos, dimensiones, cajas envolventes y transformación |
| `modelo_simulacion.json` | Con `--simulation`, parches planos con soporte y límites en metros para importar a un simulador |
| `pose_graph.json`, `registro_pares.json` | Grafo optimizado y diagnóstico por par |
| `planta.png`, `frontal.png`, `lateral.png`, `isometrica.png` | Vistas ortográficas en PNG, incluso sin escritorio |
| `reporte.json`, `reporte.md` | Parámetros, tiempos, métricas y dimensiones |

## Fusión TSDF y comparación histórica

`reconstruct` y la unión de barridos integran con `ScalableTSDFVolume` en RGB8 a partir de las poses aceptadas. Cada frame aporta los intrínsecos del manifiesto y la inversa de su pose cámara → mundo. Las capturas nuevas sin pinhole verificado pueden guardar un ajuste provisional al SDK si cubren suficiente imagen y reproducen sus rayos con p95 de hasta 1 px. El informe identifica las sesiones provisionales. Captura de nuevo si un manifiesto no tiene intrínsecos para el TSDF.

El YAML parte de un vóxel de **5 mm**, banda de **20 mm**, corte a **3,25 m** y **1000 unidades por metro**, según las profundidades en mm del manifiesto. El vóxel equivale aproximadamente al paso lateral de un píxel a 2,85 m con el focal histórico. La banda cubre cuatro vóxeles para absorber parte del ruido axial. El corte limita el aporte de las muestras lejanas, donde el ruido del Kinect v1 crece con la distancia. [Open3D](https://www.open3d.org/docs/release/python_api/open3d.pipelines.integration.ScalableTSDFVolume.html) · [Medición experimental del Kinect v1](https://www.mdpi.com/1424-8220/12/2/1437)

Ejecuta desde el directorio del proyecto con los informes históricos originales:

```powershell
$env:OMP_NUM_THREADS = "4"
& .\.venv\Scripts\python.exe -m src.benchmark_tsdf data/raw/barrido_vertical output/barrido_vertical --voxel-mm 4 --voxel-mm 5 --voxel-mm 6
& .\.venv\Scripts\python.exe -m src.benchmark_tsdf data/raw/habitacion_seis_posiciones output/habitacion_seis_posiciones
```

El barrido mantiene la proporción entre banda y vóxel. El informe JSON incluye tiempos nativos por frame, RSS del proceso muestreada después de cada integración y etapa de extracción, puntos, triángulos y dispersión de plano sobre la región común. La separación entre vistas se mide en las entradas con las poses históricas fijas. Usa `--report archivo.json` para guardarlo o `--surface-output carpeta_nueva` para guardar ambas salidas TSDF de una sola configuración. Conserva una copia histórica si vas a reconstruir esa misma sesión.

## Medir el grafo de poses sin reintegrar

La reconstrucción inicializa con vistas consecutivas y evalúa todos los pares restantes con las poses iniciales. El solapamiento inicial decide qué pares pasan a ICP punto a plano. Las aristas de lazo se incorporan como inciertas y Open3D puede podarlas durante la optimización. El JSON conserva fitness, RMSE, matriz de información en las aristas aceptadas y el motivo de cada decisión. [Referencia de multiway registration](https://www.open3d.org/docs/0.19.0/tutorial/pipelines/multiway_registration.html)

```powershell
$env:OMP_NUM_THREADS = "4"
& .\.venv\Scripts\python.exe -m src.benchmark_pose_graph data/raw/barrido_vertical output/barrido_vertical/reporte.json output/bench_pose_b21/barrido_vertical --reserve 0,2
& .\.venv\Scripts\python.exe -m src.benchmark_pose_graph data/raw/habitacion_seis_posiciones output/habitacion_seis_posiciones/reporte.json output/bench_pose_b21/habitacion_seis_posiciones --reserve 5,12 --closure 0,9
```

El benchmark excluye del ICP una franja de la superficie dominante, con un margen alrededor. Mide el espesor antes y después sobre exactamente los mismos puntos de esa franja. La comparación entre vistas usa las celdas cubiertas en ambas soluciones. Los pares reservados quedan fuera del grafo. La opción de cierre estima el desacuerdo relativo de una revisita mediante un ICP de diagnóstico independiente, usando un umbral de fitness declarado en el informe. Las poses archivadas son el punto de partida de esta comparación y se produjeron antes de reservar las muestras.

## Visor 3D en el navegador

Genera un HTML autónomo a partir de una sesión reconstruida. El visor permite rotar, acercar, cambiar de vista, mostrar los ejes en metros y ajustar el tamaño de los puntos.

```powershell
& $py -m src.web_viewer barrido_vertical
```

Abre output/barrido_vertical/visor_3d.html en un navegador compatible con WebGL.

Con TSDF, el visor lee la nube global exportada y limita la muestra que dibuja a 220 000 puntos. Los archivos de nube y malla conservan su resolución completa. Si existe un marco de recinto, el visor aplica esa transformación. Cuando el navegador no puede iniciar el modo 3D, ofrece cuatro vistas 2D. En informes históricos sin TSDF, `--voxel-mm 10` selecciona un vóxel más fino para el exportador original.

## Solución de problemas

- **El SDK no recibe pares.** Comprueba alimentación y USB, prueba otro puerto y cierra el visor del SDK u otra aplicación de cámara. Desconecta y vuelve a conectar el sensor si el SDK sigue sin entregar datos. `usbipd list` puede confirmar la presencia del dispositivo. Si usas WSL2 para procesar, captura con Windows y comparte la carpeta de datos. La captura directa con libfreenect en WSL2 requeriría transferir el USB con `usbipd` y usar otro backend.
- **Fitness bajo o registro incorrecto.** Abre `registro_pares.json` para localizar la transición. Repite esas vistas con pasos más cortos y objetos reconocibles. En un recinto con paredes muy parecidas, un fitness alto puede coexistir con una pose incorrecta. Revisa el cierre y la referencia métrica.
- **Faltan planos o la malla tiene agujeros.** Captura el piso o techo con inclinación y solapamiento suficiente. Ajusta `geometry.plane_threshold_m` o `geometry.mesh_voxel_m` según el ruido y densidad. Comprueba la nube alineada y el informe antes de usar el modelo.
- **No abre el visor.** Ejecuta `visualize` desde una sesión con escritorio y controladores gráficos. Las cuatro imágenes PNG se generan en CPU aunque no se abra la ventana.
