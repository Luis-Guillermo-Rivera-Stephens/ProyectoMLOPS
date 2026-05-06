# Stock Investment ML System

**Autores:**  

- Luis Guillermo Rivera Stephens  
- Rafael Emilio Velazco Rosas

## Descripción del Proyecto

Este proyecto consiste en el desarrollo de un sistema de Machine Learning aplicado al análisis de inversiones en bolsa, utilizando el dataset **Fundamental Stock Data** de Kaggle.

El sistema analiza variables fundamentales de empresas, como activos, efectivo, ganancias, ratios financieros y precios históricos, para generar predicciones que apoyen la toma de decisiones de inversión.

## Objetivos

Se desarrollan dos modelos principales:

### 1. Clasificación Binaria

Determina si una inversión es viable o no viable, con base en el retorno futuro de la acción.

- Output: `0` = No viable
- Output: `1` = Viable

### 2. Regresión

Predice el retorno esperado de una acción en porcentaje.

- Output: valor continuo en porcentaje

## Dataset

Se utiliza el dataset:

- **Fundamental Stock Data (Kaggle)**

Incluye variables como:

- Assets
- Cash
- Profit
- Price
- P/E Ratio
- P/S Ratio
- P/B Ratio

## Pipeline del Proyecto

El flujo del sistema está compuesto por las siguientes etapas:

### 1. Data Processing

- Limpieza de datos
- Manejo de valores nulos
- Normalización

### 2. Feature Engineering

- Cálculo de retornos históricos
- Volatilidad
- Variables derivadas financieras

### 3. Target Generation

- Clasificación: basada en retorno futuro con un umbral definido
- Regresión: retorno porcentual futuro

### 4. Model Training

- Modelo: MLP (Multi-Layer Perceptron)
- Tipo de datos: tabulares
- Entrenamiento supervisado

## Arquitectura en AWS

El sistema se apoya en los siguientes servicios de AWS:

- **Amazon S3** para almacenamiento de datasets y modelos
- **AWS Lambda** para procesos ETL y preprocesamiento
- **AWS Step Functions** para la orquestación del pipeline
- **Amazon SageMaker** para entrenamiento y despliegue del modelo
- **Amazon API Gateway** junto con **AWS Lambda** para exponer el modelo como API

## Funcionamiento del Sistema

El sistema final recibirá variables fundamentales de una empresa y devolverá:

- una probabilidad de viabilidad, en el caso del modelo de clasificación
- un retorno esperado, en el caso del modelo de regresión

## Ejemplo de Entrada

```json
{
  "assets": 1000000,
  "cash": 200000,
  "profit": 150000,
  "pe_ratio": 15,
  "ps_ratio": 3,
  "pb_ratio": 2,
  "price": 120
}
```

