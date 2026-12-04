# XOR con ReLU y la regla de la cadena

## La cadena aplicada a un peso oculto

La regla de la cadena explica por qué la red se traba. No es que esté mal: es el método con el que backpropagation calcula cuánto corregir cada peso.

Para un peso w de la neurona oculta i, que recibe la entrada x_j:

```text
∂L/∂w = Σ ½(ŷ − y) · v · ReLU'(z) · x
```

- ½(ŷ − y): error
- v: peso de salida de la neurona i
- ReLU'(z): 0 o 1
- x: entrada que multiplica a ese peso

La suma recorre las cuatro entradas y la actualización es w = w − 0.1 · ∂L/∂w. En cada término, si un factor es 0, todo el producto es 0.

## Semilla 0: por qué se congela

Al final del entrenamiento los 9 gradientes dan 0 (comprobado ejecutando el código), por distintos motivos:

| Parámetros | Por qué el gradiente es 0 |
| --- | --- |
| h2 (w1, w2, b) | z ≤ 0 en las cuatro entradas, así que ReLU' = 0 |
| h1 (w1, w2, b) | El peso de salida v1 llegó a 0 y corta la cadena |
| v2 | h2 siempre vale 0 |
| v1 | Los errores se cancelan al sumarse con h1 |
| Sesgo de salida | Los errores suman 0 |

Como la red responde siempre 0.5, los errores ŷ − y son +0.5, −0.5, −0.5, +0.5, y suman 0. Con h1 = 0.051, 0.568, 0.732, 1.249 (valores redondeados):

```text
0.5 · (0.051 − 0.568 − 0.732 + 1.249) = 0
```

La red todavía se equivoca, pero ningún cambio pequeño le indica cómo mejorar.

## Semilla 1: por qué aprende

Cada neurona se activa en alguna entrada: al principio, h1 con (0,1) y h2 con (1,0). Por eso las dos tienen gradiente y pueden ajustarse. Que ReLU' sea 0 en algunas entradas no es un problema; sí lo es que sea 0 en todas.

## Qué cambia con Tanh

La cadena es la misma, pero cambia un factor: ReLU'(z) pasa a ser 1 − tanh²(z), que es mayor que 0, aunque puede ser muy chico. Así se evita el apagado total, pero no se garantiza el éxito: Tanh falló en 5 de 50 semillas con 2000 épocas.

## Frase para la entrega

> Backpropagation aplica la regla de la cadena. Si una neurona ReLU queda inactiva en todas las entradas, su derivada es 0 y sus pesos no se actualizan.

Esto explica la neurona apagada, pero no todas las fallas: en 7 de las 37 semillas en que ReLU falla no hay ninguna neurona totalmente apagada.
