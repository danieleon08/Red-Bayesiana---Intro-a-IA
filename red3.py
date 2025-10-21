from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# Se especifica que se utilizo IA generativa para el planteamiento del esquema u orden que se iba a seguir para construir el modelo.
# En cuanto la colocación de las probailidades, variables y dependencias del modelos se hizo de manera manual basandonos en lo planteado en el documento.

# 1. Definir el grafo Bayesiano y sus respectivas dependencias

print("\n PASO 1: DEFINICIÓN DEL GRAFO BAYESIANO")
print("-----------------------------------------------------")
print("Definiendo las dependencias entre variables:")
print("• Nivel de ingreso → Acceso a productos saludables")
print("• Educación nutricional → Acceso a productos saludables")
print("• Estrés diario → Tiempo disponible")
print("• Acceso a productos saludables → Influencia social")
print("• Acceso a productos saludables → Elección saludable")
print("• Tiempo disponible → Elección saludable")
print("• Influencia social → Elección saludable")

modelo = DiscreteBayesianNetwork([
    ('NivelIngreso', 'AccesoProductos'),
    ('EducacionNutricional', 'AccesoProductos'),
    ('EstresDiario', 'TiempoDisponible'),
    ('AccesoProductos', 'InfluenciaSocial'),
    ('TiempoDisponible', 'EleccionSaludable'),
    ('InfluenciaSocial', 'EleccionSaludable')
])

#Aca se utilizo Ia generativa para imprimir el resumen del grafo
print(f"\nGrafo bayesiano creado con {len(modelo.nodes())} nodos y {len(modelo.edges())} aristas")
print(f"Nodos: {list(modelo.nodes())}")
print(f"Aristas: {list(modelo.edges())}")

# 2. Definir las Tablas de Probabilidad (CPDs)

print("\nPASO 2: DEFINICIÓN DE TABLAS DE PROBABILIDAD")
print("-----------------------------------------------------")

# variables raíz
print("\n VARIABLES RAÍZ (Sin dependencias):")

tabla_ingreso = TabularCPD('NivelIngreso', 2, [[0.7], [0.3]])  # 0=Bajo, 1=Alto
print(" NivelIngreso: P(Bajo)=0.70, P(Alto)=0.30")

tabla_educacion = TabularCPD('EducacionNutricional', 2, [[0.5], [0.5]])  # 0=Baja, 1=Alta
print(" EducacionNutricional: P(Baja)=0.50, P(Alta)=0.50")

tabla_estres = TabularCPD('EstresDiario', 2, [[0.6], [0.4]])  # 0=Bajo, 1=Alto
print(" EstresDiario: P(Bajo)=0.60, P(Alto)=0.40")

# TIEMPO DISPONIBLE | ESTRÉS DIARIO
tabla_tiempo = TabularCPD(
    variable='TiempoDisponible',
    variable_card=2,
    values=[
        [0.8, 0.35],  # Suficiente
        [0.2, 0.65]   # Escaso
    ],
    evidence=['EstresDiario'],
    evidence_card=[2]
)
print("\n TiempoDisponible | EstrésDiario:")
print("   P(Suficiente | Bajo)=0.8, P(Escaso | Bajo)=0.2")
print("   P(Suficiente | Alto)=0.35, P(Escaso | Alto)=0.65")

# ACCESO A PRODUCTOS | INGRESO, EDUCACIÓN
tabla_acceso = TabularCPD(
    variable='AccesoProductos',
    variable_card=2,
    values=[
        [0.9, 0.7, 0.55, 0.25],  # Adecuado
        [0.1, 0.3, 0.45, 0.75]   # Limitado
    ],
    evidence=['NivelIngreso', 'EducacionNutricional'],
    evidence_card=[2, 2]
)
print("\n AccesoProductos | NivelIngreso, EducacionNutricional:")
print("   P(Adecuado | Alto, Alta)=0.9, P(Limitado)=0.1")
print("   P(Adecuado | Alto, Baja)=0.7, P(Limitado)=0.3")
print("   P(Adecuado | Bajo, Alta)=0.55, P(Limitado)=0.45")
print("   P(Adecuado | Bajo, Baja)=0.25, P(Limitado)=0.75")

# INFLUENCIA SOCIAL | ACCESO
tabla_influencia = TabularCPD(
    variable='InfluenciaSocial',
    variable_card=2,
    values=[
        [0.75, 0.4],  # Positiva
        [0.25, 0.6]   # Negativa
    ],
    evidence=['AccesoProductos'],
    evidence_card=[2]
)
print("\n InfluenciaSocial | AccesoProductos:")
print("   P(Positiva | Adecuado)=0.75, P(Negativa)=0.25")
print("   P(Positiva | Limitado)=0.40, P(Negativa)=0.60")


# ELECCIÓN SALUDABLE | TIEMPO, INFLUENCIA
tabla_eleccion = TabularCPD(
    variable='EleccionSaludable',
    variable_card=2,
    values=[
        [0.9, 0.75, 0.65, 0.45],  # Sí
        [0.1, 0.25, 0.35, 0.55]   # No
    ],
    evidence=['TiempoDisponible', 'InfluenciaSocial'],
    evidence_card=[2, 2]
)
print("\n EleccionSaludable | AccesoProductos, TiempoDisponible, InfluenciaSocial:")
print("   Valores tomados de la tabla del modelo teórico.")

# 3. Agregar tablas al modelo

modelo.add_cpds(
    tabla_ingreso, tabla_educacion, tabla_estres,
    tabla_tiempo, tabla_acceso, tabla_influencia, tabla_eleccion
)

# 4. Validar el modelo

assert modelo.check_model(), "La red no es válida"

# 5. Crear el objeto de inferencia

inferencia = VariableElimination(modelo)
print(" Modelo de inferencia creado exitosamente")


# 6. Consultas de inferencia ( 5 preguntas de inferencia )

print("\n===== PREGUNTAS DE INFERENCIAS - RED BAYESIANA: ELECCIÓN SALUDABLE 🥦 =====")

# 1. P(EleccionSaludable)
print("\n1. P(EleccionSaludable):")
resultado1 = inferencia.query(variables=['EleccionSaludable'])
print("Distribución completa (Sí / No):", resultado1.values)
print(f"Probabilidad global de elección saludable: {resultado1.values[0]*100:.2f}%")

# 2. P(AccesoProductos = Adecuado | Ingreso=Bajo, Educación=Alta)
print("\n3. P(AccesoProductos = Adecuado | Ingreso=Bajo, Educación=Alta):")
resultado3 = inferencia.query(
    variables=['AccesoProductos'],
    evidence={'NivelIngreso': 0, 'EducacionNutricional': 1}
)
print("Distribución completa (Adecuado / Limitado):", resultado3.values)
print(f"Probabilidad de acceso adecuado: {resultado3.values[0]*100:.2f}%")

# 3. P(TiempoDisponible = Suficiente | Estrés=Bajo)
print("\n4. P(TiempoDisponible = Suficiente | Estrés=Bajo):")
resultado4 = inferencia.query(
    variables=['TiempoDisponible'],
    evidence={'EstresDiario': 0}
)
print("Distribución completa (Suficiente / Escaso):", resultado4.values)
print(f"Probabilidad de tiempo suficiente: {resultado4.values[0]*100:.2f}%")

# 4. P(EleccionSaludable = Sí | Acceso=Limitado, Influencia=Negativa)
print("\n5. P(EleccionSaludable = Sí | Acceso=Limitado, Influencia=Negativa):")
resultado5 = inferencia.query(
    variables=['EleccionSaludable'],
    evidence={'AccesoProductos': 1, 'InfluenciaSocial': 1}
)
print("Distribución completa (Sí / No):", resultado5.values)
print(f"Probabilidad de elección saludable: {resultado5.values[0]*100:.2f}%")

# 5. P(EleccionSaludable = Sí | Ingreso=Alto, Educación=Alta, Estrés=Alto)
print("\n2. P(EleccionSaludable = Sí | Ingreso=Alto, Educación=Alta, Estrés=Alto):")
resultado2 = inferencia.query(
    variables=['EleccionSaludable'],
    evidence={'NivelIngreso': 1, 'EducacionNutricional': 1, 'EstresDiario': 1}
)
print("Distribución completa (Sí / No):", resultado2.values)
print(f"Probabilidad de elección saludable (Sí): {resultado2.values[0]*100:.2f}%")

