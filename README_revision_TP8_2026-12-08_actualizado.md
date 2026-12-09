# Informe de revisión técnica — TP8, parte 1
**Fecha:** 09/12/2026  
**Notebook:** `entrega_prueba_agus_v2_(1).ipynb`  
**Alcance:** 29 celdas. Reejecución de las definiciones y cuatro entrenamientos principales en Python; verificación independiente de los nueve gradientes mediante fórmulas analíticas. No se ejecutaron las gráficas ni el barrido completo de semillas; sus resultados se leen del notebook. Actualización: se verificaron engine.py y nn.py de la rama main de jwackito/michigrad el 09/12/2026 y se comprobó que las fuentes de las 29 celdas coinciden con el notebook previamente auditado. Se conservan las mediciones de aquella auditoría; no se repitieron los entrenamientos en esta actualización. No se inspeccionó el README de entrega ni se fijó un hash de commit.

## 1. Dictamen
La arquitectura 2–2–1, MSE, backpropagation y actualización de parámetros son correctos para una salida lineal. Los cuatro entrenamientos reproducen los resultados guardados. La incorporación directa del código de Michigrad es consistente con la indicación del profesor comunicada por la estudiante. La comparación con el repositorio confirma que las clases originales se conservan; no se requiere una importación externa. Tanh no existe como método de Value en la versión consultada y se implementa correctamente mediante operaciones del motor original. Se recomienda acreditar el repositorio y, para reproducibilidad, registrar el commit utilizado.

## 2. Auditoría por sección y celda

| Celda | Sección | Diagnóstico y acción |
|---|---|---|
| 1 | Colab | Enlace de apertura; no afecta el cálculo. No se verificó el enlace remoto. |
| 2 | Presentación | Correcta separación de ejercicios 1,2,4,5 y README para 3,6; README no adjunto. |
| 3 | Value | Derivadas locales y acumulación correctas; código original de Michigrad incorporado directamente; correcto según la indicación docente. `math` se importa después: funciona al ejecutar todo en orden, pero conviene importar antes. |
| 4 | Module | `zero_grad()` reinicia los parámetros; correcto con grafos nuevos por época. |
| 5 | Layer | Agrupa neuronas y parámetros correctamente. Devuelve escalar si nout=1: válido para salida final, no general para capas ocultas de ancho 1. |
| 6 | Neuron | Pesos uniformes [-1,1], bias cero, suma ponderada y ReLU correctos. `zip` trunca entradas de tamaño incorrecto; validar dimensiones. |
| 7 | MLP | Crea Layer(2,2) no lineal y Layer(2,1) lineal; 9 parámetros. |
| 8 | Imports y XOR | Datos y orden correctos. Mover imports al comienzo. |
| 9 | Entrenamiento/evaluación | MSE, zero_grad, backward y actualización correctos. Usar len(Y) en lugar de 4. Historial registra pérdida anterior a la actualización; umbral estricto sensible a redondeo. |
| 10 | ReLU descripción | Arquitectura correcta. |
| 11 | ReLU seed 0 | Fallo reproducido; H2 muerta y H1 afín sobre las cuatro entradas. |
| 12 | ReLU seed 1 | Éxito reproducido; no eliminar este contraejemplo. |
| 13 | Tanh descripción | El código real usa `MLPTanh()`, no `MLP(2,[2,1])`; corregir únicamente esa descripción. Confirmado: Michigrad original no incluye `tanh()`; construirla con `exp()` es correcto. |
| 14 | Tanh y MLPTanh | Fórmula y derivada correctas; salida lineal y misma inicialización. La función externa `tanh(v)` conserva Value original y permite diferenciación automática. Riesgo de overflow en exp(2z) para z positivo grande; no observado en los entrenamientos auditados. |
| 15 | Tanh seed 0 | Éxito reproducido. |
| 16 | Tanh seed 1 | Éxito reproducido; cambiar etiqueta a Tanh seed 1. |
| 17 | Curva descripción | Corregir '0 q 2000' a índices 0–1999; pérdida previa al update. |
| 18 | Curva MSE | Comparación válida; escala log opcional para pérdidas pequeñas. |
| 19 | Evolución de pesos | Son seis pesos y tres sesgos, no nueve pesos estrictamente. Explicación de H2 correcta. |
| 20 | Historial parámetros | Orden correcto; 2001 muestras (inicial + 2000 actualizaciones). Repite entrenamiento; conviene unificar funciones. |
| 21 | Plano oculto | Correcto: representa activaciones, no entradas originales. |
| 22 | Scatter | Útil para separabilidad; añadir recta de decisión v1*h1+v2*h2+b=0.5 cuando sea posible. |
| 23 | Estadística descripción | Dice 100 semillas pero se ejecutan 50 (0–49). |
| 24 | Barrido | Resultados guardados: 10/50 vs 4/50, 12/50 vs 17/50, 13/50 vs 45/50. No reejecutados. No generalizar a todas las semillas o hiperparámetros. |
| 25 | Grafo | Descripción correcta; distinguir derivada de activación de derivada de pérdida. |
| 26 | Encabezado ReLU | Correcto. |
| 27 | Grafo ReLU | `y.backward()` calcula gradiente de una neurona para [0,1], no MSE. H2 seed 1 puede estar apagada aquí y activa en [1,0]. Modifica gradientes del modelo. |
| 28 | Encabezado Tanh | Correcto. |
| 29 | Grafo Tanh | Misma observación que celda 27; mostrar las cuatro entradas y gradientes de MSE por separado. |

## 3. Derivadas de Value (celda 3)
Para cada operación, el gradiente entrante se multiplica por la derivada local:
- Suma: 1 para cada operando.
- Multiplicación: el valor del otro operando.
- Potencia: n*x**(n-1).
- Exponencial: exp(x).
- ReLU: 0 si z<0, 1 si z>0; en cero no es diferenciable y se adopta 0.
- División: composición de potencia -1 y multiplicación.
- Tanh: 1-tanh(z)**2. El grafo de exp y división obtiene la misma derivada por regla de la cadena.
El uso de += y el recorrido topológico inverso son correctos. `backward()` no limpia gradientes intermedios si se reutiliza el mismo grafo; el entrenamiento construye uno nuevo en cada época y reinicia los parámetros, por lo que no presenta ese problema.

## 4. Verificación independiente de gradientes
Para cada ejemplo, z_j = w_j1*x1+w_j2*x2+b_j, h_j=phi(z_j), pred=v1*h1+v2*h2+b3. MSE = sum((pred-y)^2)/4.
Definiendo d_i=(pred_i-y_i)/2:
- dL/dv_j = sum(d_i*h_ij)
- dL/db3 = sum(d_i)
- dL/dw_jk = sum(d_i*v_j*phi'(z_ij)*x_ik)
- dL/db_j = sum(d_i*v_j*phi'(z_ij))
Se calcularon independientemente con NumPy y se compararon con `Value.backward()` para los nueve parámetros al inicio y después de 2000 épocas. Se adoptó la misma convención ReLU'(0)=0.

| Red | Semilla | Momento | MSE | Máxima diferencia absoluta de gradientes |
|---|---:|---|---:|---:|
| ReLU | 0 | initial | 0.48669541 | 1.110e-16 |
| ReLU | 0 | final | 0.25 | 5.551e-17 |
| ReLU | 1 | initial | 0.53054165 | 2.220e-16 |
| ReLU | 1 | final | 9.6622552e-31 | 5.419e-16 |
| Tanh | 0 | initial | 0.43711421 | 2.776e-17 |
| Tanh | 0 | final | 1.8648245e-24 | 1.902e-16 |
| Tanh | 1 | initial | 0.50225725 | 5.551e-17 |
| Tanh | 1 | final | 1.1826751e-29 | 1.374e-16 |

Las diferencias son del orden del redondeo de punto flotante. No se detectó error en backpropagation. Las diferencias finitas centrales cerca de z=0 no son una prueba válida de la convención de ReLU en el quiebre.

## 5. Pesos y gradientes por parámetro
Valores obtenidos en la reejecución; pueden variar en los últimos bits. Orden: h1.w1, h1.w2, h1.b, h2.w1, h2.w2, h2.b, out.w1, out.w2, out.b.

### ReLU, semilla 0

| Parámetro | Inicial | Gradiente inicial | Primer update esperado (lr=0.1) | Final | Gradiente final |
|---|---:|---:|---:|---:|---:|
| h1.w1 | 0.688843703 | -0.010793296 | 0.689923033 | 0.681450721 | 2.465e-32 |
| h1.w2 | 0.515908806 | -0.010837263 | 0.516992532 | 0.516550655 | 0.000e+00 |
| h1.b | 0.000000000 | -0.021936853 | 0.002193685 | 0.051056057 | -6.163e-32 |
| h2.w1 | -0.158856838 | 0 | -0.158856838 | -0.158856838 | 0.000e+00 |
| h2.w2 | -0.482166499 | 0 | -0.482166499 | -0.482166499 | 0.000e+00 |
| h2.b | 0.000000000 | 0 | 0.000000000 | 0.000000000 | 0.000e+00 |
| out.w1 | 0.022549443 | -0.57766098 | 0.080315541 | 0.000000000 | -2.776e-17 |
| out.w2 | -0.190131725 | 0 | -0.190131725 | -0.190131725 | 0.000e+00 |
| out.b | 0.000000000 | -0.9728335 | 0.097283350 | 0.500000000 | -1.665e-16 |

| Entrada | z1 inicial | z2 inicial | z1 final | z2 final |
|---|---:|---:|---:|---:|
| [0, 0] | 0 | 0 | 0.051056057 | 0 |
| [0, 1] | 0.51590881 | -0.4821665 | 0.56760671 | -0.4821665 |
| [1, 0] | 0.6888437 | -0.15885684 | 0.73250678 | -0.15885684 |
| [1, 1] | 1.2047525 | -0.64102334 | 1.2490574 | -0.64102334 |

### ReLU, semilla 1

| Parámetro | Inicial | Gradiente inicial | Primer update esperado (lr=0.1) | Final | Gradiente final |
|---|---:|---:|---:|---:|---:|
| h1.w1 | -0.731271512 | 0 | -0.731271512 | -1.002487836 | 0.000e+00 |
| h1.w2 | 0.694867474 | 0.0045938728 | 0.694408087 | 1.002487836 | -4.984e-16 |
| h1.b | 0.000000000 | 0.0045938728 | -0.000459387 | 0.000000000 | -1.565e-18 |
| h2.w1 | 0.527549238 | 0.053392944 | 0.522209944 | 0.919055188 | -5.436e-16 |
| h2.w2 | -0.489861949 | 0.00019229205 | -0.489881178 | -0.919055188 | 0.000e+00 |
| h2.b | 0.000000000 | 0.053392944 | -0.005339294 | 0.000000000 | -1.707e-18 |
| out.w1 | -0.009129826 | -0.34963786 | 0.025833961 | 0.997518338 | -5.008e-16 |
| out.w2 | -0.101017870 | -0.27790341 | -0.073227530 | 1.088073940 | -4.592e-16 |
| out.b | 0.000000000 | -1.0317215 | 0.103172150 | 0.000000000 | -3.321e-17 |

| Entrada | z1 inicial | z2 inicial | z1 final | z2 final |
|---|---:|---:|---:|---:|
| [0, 0] | 0 | 0 | 4.1214367e-17 | 1.7484224e-17 |
| [0, 1] | 0.69486747 | -0.48986195 | 1.0024878 | -0.91905519 |
| [1, 0] | -0.73127151 | 0.52754924 | -1.0024878 | 0.91905519 |
| [1, 1] | -0.036404038 | 0.037687289 | 4.1214367e-17 | 1.7484224e-17 |

### Tanh, semilla 0

| Parámetro | Inicial | Gradiente inicial | Primer update esperado (lr=0.1) | Final | Gradiente final |
|---|---:|---:|---:|---:|---:|
| h1.w1 | 0.688843703 | -0.0065070181 | 0.689494405 | 1.825120822 | -1.925e-13 |
| h1.w2 | 0.515908806 | -0.0074671271 | 0.516655519 | 1.867185345 | -1.781e-13 |
| h1.b | 0.000000000 | -0.014405296 | 0.001440530 | -0.476947093 | 2.127e-13 |
| h2.w1 | -0.158856838 | 0.080511039 | -0.166907942 | -0.773307985 | 1.971e-13 |
| h2.w2 | -0.482166499 | 0.06053209 | -0.488219708 | -0.782075408 | 1.950e-13 |
| h2.b | 0.000000000 | 0.14921343 | -0.014921343 | 0.929296281 | -3.516e-13 |
| out.w1 | 0.022549443 | -0.44740824 | 0.067290266 | 1.486954097 | -2.504e-13 |
| out.w2 | -0.190131725 | 0.24212368 | -0.214344093 | 1.666182202 | -3.545e-13 |
| out.b | 0.000000000 | -0.86716825 | 0.086716825 | -0.556852340 | 3.301e-13 |

| Entrada | z1 inicial | z2 inicial | z1 final | z2 final |
|---|---:|---:|---:|---:|
| [0, 0] | 0 | 0 | -0.47694709 | 0.92929628 |
| [0, 1] | 0.51590881 | -0.4821665 | 1.3902383 | 0.14722087 |
| [1, 0] | 0.6888437 | -0.15885684 | 1.3481737 | 0.1559883 |
| [1, 1] | 1.2047525 | -0.64102334 | 3.2153591 | -0.62608711 |

### Tanh, semilla 1

| Parámetro | Inicial | Gradiente inicial | Primer update esperado (lr=0.1) | Final | Gradiente final |
|---|---:|---:|---:|---:|---:|
| h1.w1 | -0.731271512 | 0.002924484 | -0.731563960 | -1.425331213 | 6.649e-16 |
| h1.w2 | 0.694867474 | 0.0028136042 | 0.694586113 | 1.452860070 | -6.921e-16 |
| h1.b | 0.000000000 | 0.0057222549 | -0.000572225 | 0.791603319 | -3.970e-16 |
| h2.w1 | 0.527549238 | 0.040546092 | 0.523494629 | 1.245267352 | -8.438e-16 |
| h2.w2 | -0.489861949 | 0.038649338 | -0.493726882 | -1.267339586 | 7.573e-16 |
| h2.b | 0.000000000 | 0.079020258 | -0.007902026 | 0.658847174 | -4.718e-16 |
| out.w1 | -0.009129826 | 0.037030785 | -0.012832904 | -1.203158053 | 9.460e-16 |
| out.w2 | -0.101017870 | -0.034365211 | -0.097581349 | -1.234242537 | 1.097e-15 |
| out.b | 0.000000000 | -1.0031176 | 0.100311761 | 1.506154963 | -8.882e-16 |

| Entrada | z1 inicial | z2 inicial | z1 final | z2 final |
|---|---:|---:|---:|---:|
| [0, 0] | 0 | 0 | 0.79160332 | 0.65884717 |
| [0, 1] | 0.69486747 | -0.48986195 | 2.2444634 | -0.60849241 |
| [1, 0] | -0.73127151 | 0.52754924 | -0.63372789 | 1.9041145 |
| [1, 1] | -0.036404038 | 0.037687289 | 0.81913218 | 0.63677494 |

## 6. Interpretación de resultados
ReLU semilla 0: H2 tiene pesos -0.158856838 y -0.482166499, bias 0; todas sus preactivaciones son <=0. Sus tres gradientes son cero desde el inicio y los parámetros no cambian. H1 termina activa en las cuatro entradas; la red se reduce a una función afín sobre XOR. El peso de salida de H1 tiende a cero y el bias de salida a 0.5. MSE=0.25. El 25% mostrado no es evidencia de un error de derivación: las predicciones son prácticamente 0.5, pero una queda apenas por encima del umbral debido al redondeo binario. Mostrar precisión completa y marcar casos cercanos al umbral como ambiguos; si se cambia el criterio, documentarlo y aplicarlo a todas las redes.

ReLU semilla 1: ambas neuronas aprenden aproximadamente h1=1.00249*ReLU(x2-x1) y h2=0.919055*ReLU(x1-x2); los pesos de salida compensan las escalas. La red obtiene 100%. Es una prueba experimental contra la incapacidad universal de ReLU.

Tanh semillas 0 y 1: ambas obtienen 100%; sus pesos cambian y las pérdidas finales son próximas a cero. Los gradientes finales pequeños son esperables cuando el error es pequeño. Tanh tiene gradiente positivo para entradas finitas, aunque puede saturarse; no garantiza convergencia.

## 7. Estadística (salidas guardadas, no reejecutadas)
| Épocas | ReLU | Tanh |
|---:|---:|---:|
| 100 | 20% | 8% |
| 300 | 24% | 34% |
| 2000 | 26% | 90% |

Misma semilla, distribución de pesos, bias cero, salida lineal, MSE y lr=0.1: comparación razonable. Tanh no es superior en todos los presupuestos de entrenamiento. Corregir título a 50 semillas o ejecutar 100 realmente. Reportar además MSE y casos ambiguos.

## 8. Correcciones recomendadas antes de entregar
1. Conservar Value, Module, Neuron, Layer y MLP incorporados directamente al Notebook, según la recomendación docente. Mantener tanh(v), NeuronaTanh y MLPTanh como extensiones documentadas.
2. Documentar repositorio de origen, versión/commit y decisión de salida lineal. No se necesita instalar Michigrad como dependencia externa para este Notebook.
3. Corregir etiqueta de celda 16, descripción de celda 13 y cantidad de semillas.
4. Agregar diagnóstico de preactivaciones, activaciones y gradientes de MSE antes de actualizar pesos.
5. Mantener el éxito de ReLU seed 1 y explicar por qué la premisa del ejercicio 3 no es universal.
6. Reiniciar kernel y ejecutar todo; comprobar Graphviz y sus binarios si se conserva la sección extra.
7. Entregar README.md con respuestas 3 y 6 y entrega.ipynb ejecutado, según la consigna discutida. Este informe es de auditoría, no reemplaza automáticamente ese README.

## 9. Código sugerido para diagnóstico de gradientes de pérdida
```python
red = red_relu
red.zero_grad()
loss = sum((red(x)-y)**2 for x,y in zip(X,Y)) / len(Y)
loss.backward()
for name, p in zip(nombres, red.parameters()):
    print(name, f"data={p.data:.12g}", f"grad={p.grad:.12g}")
```
Este código calcula gradientes de la pérdida global, a diferencia de los grafos individuales. No actualiza los pesos.

## 10. Conclusión
No se identificó un error matemático en las derivadas, pesos o entrenamiento principal. Se retira el riesgo de cumplimiento atribuido a la ausencia de importación externa. Persisten errores de documentación, precisión de clasificación y alcance de la interpretación de los grafos. La auditoría no modifica el notebook original.

## 11. Actualización: comparación con Michigrad original

Fuentes consultadas el 09/12/2026:
- [Repositorio jwackito/michigrad](https://github.com/jwackito/michigrad)
- [engine.py](https://github.com/jwackito/michigrad/blob/main/michigrad/engine.py)
- [nn.py](https://github.com/jwackito/michigrad/blob/main/michigrad/nn.py)

Comparación visual método por método (sin diferencias funcionales identificadas en las clases originales; no es una certificación byte a byte):

| Clase | Celda (numeración desde 1) | Resultado |
|---|---:|---|
| Value | 3 | Coinciden constructor, operaciones aritméticas, ReLU, exp, backward y representación. El import math está en la celda 8. |
| Module | 4 | Coinciden zero_grad y parameters. |
| Layer | 5 | Coinciden constructor, llamada, parameters y representación. |
| Neuron | 6 | Coinciden inicialización uniforme, bias cero, activación y parámetros. |
| MLP | 7 | Coinciden construcción de capas, propagación, parámetros y representación. |
| tanh(v) | 14 | Extensión mediante operaciones originales de Value. |
| NeuronaTanh | 14 | Extensión con Tanh en lugar de ReLU. |
| MLPTanh | 14 | Extensión de arquitectura fija 2–2–1, salida lineal original. |

### 11.1. Corrección específica de la celda 13 (Markdown)

Texto sugerido para sustituir la descripción actual:

```markdown
## Ejercicios 4 y 5 · Red con Tanh

`MLPTanh()` crea una red con 2 entradas, una capa oculta de 2 neuronas
con Tanh y una neurona de salida lineal. Se entrena con dos semillas distintas.

Michigrad no incluye un método `tanh()` en la versión consultada.
Por ello se implementa una función externa `tanh(v)` mediante las
operaciones de la clase Value original:

$$
\\tanh(z)=\\frac{e^{2z}-1}{e^{2z}+1}
$$

Michigrad calcula automáticamente sus derivadas mediante backpropagation.
El código fuente original se incorpora directamente al Notebook,
siguiendo la recomendación del profesor.
```

### 11.2. Justificación de la derivada de Tanh

Sea e = exp(2z). Entonces de/dz = 2e.
La derivada de (e-1)/(e+1) respecto de e es 2/(e+1)^2.
Por la regla de la cadena:

$$
\\frac{d\\tanh(z)}{dz}=\\frac{4e^{2z}}{(e^{2z}+1)^2}=1-\\tanh^2(z).
$$

La función externa usa objetos Value durante todo el cálculo, sin extraer
.data ni desconectar el grafo. La exponencial compartida recibe las
contribuciones de numerador y denominador mediante la acumulación +=.
No es necesario añadir un método tanh a Value ni definir manualmente su
backward. La auditoría numérica de la sección 4 respalda esta implementación.

### 11.3. Decisión final

Mantener la implementación actual de Michigrad y sus extensiones Tanh.
Corregir la descripción de la celda 13 y la etiqueta de la celda 16.
Acreditar el repositorio original en el Notebook. La recomendación de
importar externamente queda reemplazada por esta conclusión. No se
modificó el Notebook ni se verificó un commit inmutable del repositorio.
