# Práctica 8 (Parte 1): XOR con ReLU y Tanh

La implementación y las salidas están en `entrega.ipynb`.

## Sobre las semillas

Los pesos iniciales se eligen al azar entre -1 y 1 (los sesgos arrancan en 0). `random.seed(n)` fija esa secuencia, así que con la misma semilla se obtiene siempre el mismo resultado. Con otra semilla la red arranca en otro punto, y por eso a veces aprende XOR y a veces no.

Entrenando 50 semillas (0 a 49) durante 2000 épocas:

| Activación oculta | Aprende XOR |
|---|---|
| ReLU | 13 de 50 |
| Tanh | 45 de 50 |

## 3. ¿Por qué la red con ReLU no aprende XOR correctamente?

La arquitectura **sí puede representar** XOR en **algunos casos**. 
Por ejemplo, con `h1 = ReLU(x1 - x2)`, `h2 = ReLU(x2 - x1)` y `salida = h1 + h2`. Con la semilla 1 la red encuentra esta solución. 
El problema es que **en la mayoría de las inicializaciones el descenso por gradiente no la encuentra**.

La causa principal son las **neuronas muertas**. ReLU devuelve 0 para toda entrada negativa, y ahí su gradiente también es 0. Si una neurona da 0 para las cuatro entradas, sus pesos no se actualizan más.

Es lo que pasa con la semilla 0: `h2` nace con sus dos pesos negativos y nunca se activa. Queda solo `h1`, que es positiva en las cuatro entradas y por lo tanto se comporta como una función lineal. XOR no es linealmente separable, así que lo mejor que puede hacer la red es responder 0.5 a todo, con un error de 0.25. (El 25 % de exactitud sale del redondeo de valores que están justo en el umbral de 0.5.)

De las 37 semillas que fallan:

- en 19 hay una neurona muerta desde el inicio,
- en 11 una neurona muere durante el entrenamiento,
- en 7 no muere ninguna, pero la red queda estancada en una solución que no resuelve XOR.

## 6. ¿Por qué la red con Tanh sí aprende XOR?

Tanh es no lineal y su salida va de -1 a 1. Las dos neuronas ocultas transforman las cuatro entradas en puntos nuevos que **sí se pueden separar con una recta**, y la neurona de salida (lineal) traza esa separación. Se ve en el gráfico del plano de las neuronas ocultas.

La diferencia con ReLU está en el gradiente. La derivada de Tanh es `1 - tanh²(z)`: puede ser muy chica si la neurona se satura, pero no se anula para entradas negativas. Una neurona que empieza con pesos negativos sigue recibiendo señal para corregirse.

Tampoco es infalible: falla en 5 de las 50 semillas, que quedan con un error cercano a 0.127. Además necesita más épocas: con 100 épocas aprende en 4 semillas (ReLU en 10), con 300 en 17 (ReLU en 12) y con 2000 en 45 (ReLU en 13).
