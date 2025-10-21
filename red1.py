from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# Se especifica que se utilizo IA generativa para el planteamiento del esquema u orden que se iba a seguir para construir el modelo.
# En cuanto la colocación de las probailidades, variables y dependencias del modelos se hizo de manera manual basandonos en lo planteado en el documento.

# 1. Definir el grafo Bayesiano y sus respectivas dependencias
print("\n PASO 1: DEFINICIÓN DEL GRAFO BAYESIANO")
print("-----------------------------------------------------" )
print("Definiendo las dependencias entre variables:")
print("• Presupuesto → EstrategiaMarketing")
print("• Experiencia → EstrategiaMarketing") 
print("• EstrategiaMarketing → Opiniones")
print("• Género → Opiniones")
print("• EstrategiaMarketing → Competencia")
print("• Opiniones → Éxito")
print("• Competencia → Éxito")

modelo = DiscreteBayesianNetwork([
    ('Presupuesto', 'EstrategiaMarketing'),
    ('Experiencia', 'EstrategiaMarketing'),
    ('EstrategiaMarketing', 'Opiniones'),
    ('Género', 'Opiniones'),
    ('EstrategiaMarketing', 'Competencia'),  
    ('Opiniones', 'Éxito'),
    ('Competencia', 'Éxito')
])

#Aca se utilizo Ia generativa para imprimir el resumen del grafo
print(f"\nGrafo bayesiano creado con {len(modelo.nodes())} nodos y {len(modelo.edges())} aristas")
print(f"Nodos: {list(modelo.nodes())}")
print(f"Aristas: {list(modelo.edges())}")


# 2. Definir las Tablas de Probabilidad (CPDs)
print("\nPASO 2: DEFINICIÓN DE TABLAS DE PROBABILIDAD")
print("-----------------------------------------------------" )

#  Variables raíz 
print("\n VARIABLES RAÍZ (Sin dependencias):")
print("Creando tablas de probabilidad para variables independientes...")

tabla_presupuesto = TabularCPD('Presupuesto', 2, [[0.65], [0.35]])  # 0=Bajo, 1=Alto
print(f" Presupuesto: P(Bajo)={0.65:.2f}, P(Alto)={0.35:.2f}")

tabla_experiencia = TabularCPD('Experiencia', 2, [[0.55], [0.45]])  # 0=Baja, 1=Alta
print(f" Experiencia: P(Baja)={0.55:.2f}, P(Alta)={0.45:.2f}")

tabla_genero = TabularCPD('Género', 2, [[0.40], [0.60]])  # 0=Nicho, 1=Popular
print(f" Género: P(Nicho)={0.40:.2f}, P(Popular)={0.60:.2f}")


tabla_marketing = TabularCPD(
    variable='EstrategiaMarketing',
    variable_card=2,
    values=[
    #   (P=0,E=0) | (P=0,E=1) | (P=1,E=0) | (P=1,E=1) ; donde P=Presupuesto, E=Experiencia
        [0.75, 0.4, 0.3, 0.1],  # Estrategia Mala
        [0.25, 0.6, 0.7, 0.9]   # Estrategia Buena
    ],
    evidence=['Presupuesto', 'Experiencia'],
    evidence_card=[2, 2]
)

print(" Tabla EstrategiaMarketing:")
print("   Condiciones: (Presupuesto, Experiencia)")
print("   P(Mala | Bajo, Baja) = 0.75    P(Buena | Bajo, Baja) = 0.25")
print("   P(Mala | Bajo, Alta) = 0.40   P(Buena | Bajo, Alta) = 0.60")
print("   P(Mala | Alto, Baja) = 0.30   P(Buena | Alto, Baja) = 0.70")
print("   P(Mala | Alto, Alta) = 0.10   P(Buena | Alto, Alta) = 0.90")


tabla_competencia = TabularCPD(
    variable='Competencia',
    variable_card=2,
    values=[
    #   (EM=0) | (EM=1) ; donde EM=EstrategiaMarketing
        [0.7, 0.4],  # Alta competencia
        [0.3, 0.6]   # Baja competencia
    ],
    evidence=['EstrategiaMarketing'],
    evidence_card=[2]
)

print(" Tabla Competencia:")
print("   P(Alta | Estrategia Mala) = 0.70   P(Baja | Estrategia Mala) = 0.30")
print("   P(Alta | Estrategia Buena) = 0.40  P(Baja | Estrategia Buena) = 0.60")


tabla_opiniones = TabularCPD(
    variable='Opiniones',
    variable_card=2,
    values=[
    #   (EM=0,G=0) | (EM=0,G=1) | (EM=1,G=0) | (EM=1,G=1) ; donde EM=EstrategiaMarketing, G=Género 
        [0.8, 0.5, 0.3, 0.15],  # Negativas
        [0.2, 0.5, 0.7, 0.85]   # Positivas
    ],
    evidence=['EstrategiaMarketing', 'Género'],
    evidence_card=[2, 2]
)

print(" Tabla Opiniones:")
print("   Condiciones: (EstrategiaMarketing, Género)")
print("   P(Negativas | Mala, Nicho) = 0.80   P(Positivas | Mala, Nicho) = 0.20")
print("   P(Negativas | Mala, Popular) = 0.50  P(Positivas | Mala, Popular) = 0.50")
print("   P(Negativas | Buena, Nicho) = 0.30   P(Positivas | Buena, Nicho) = 0.70")
print("   P(Negativas | Buena, Popular) = 0.15 P(Positivas | Buena, Popular) = 0.85")


tabla_exito = TabularCPD(
    variable='Éxito',
    variable_card=2,
    values=[
    #   (O=0,C=0) | (O=0,C=1) | (O=1,C=0) | (O=1,C=1) ; donde O=Opiniones, C=Competencia
        [0.9, 0.6, 0.3, 0.05],  # No éxito
        [0.1, 0.4, 0.7, 0.95]   # Éxito
    ],
    evidence=['Opiniones', 'Competencia'],
    evidence_card=[2, 2]
)

print(" Tabla Éxito:")
print("   Condiciones: (Opiniones, Competencia)")
print("   P(No Éxito | Negativas, Alta) = 0.90   P(Éxito | Negativas, Alta) = 0.10")
print("   P(No Éxito | Negativas, Baja) = 0.60   P(Éxito | Negativas, Baja) = 0.40")
print("   P(No Éxito | Positivas, Alta) = 0.30   P(Éxito | Positivas, Alta) = 0.70")
print("   P(No Éxito | Positivas, Baja) = 0.05   P(Éxito | Positivas, Baja) = 0.95")

# 3. Agregar tablas al modelo

modelo.add_cpds(
    tabla_presupuesto, tabla_experiencia, tabla_genero,
    tabla_marketing, tabla_competencia, tabla_opiniones, tabla_exito
)

# 4. Validar el modelo

assert modelo.check_model(), "La red no es válida"

# 5. Crear el objeto de inferencia

inferencia = VariableElimination(modelo)
print(" Modelo de inferencia creado exitosamente")

# 6. Consultas de inferencia ( 5 preguntas de inferencia )

print("\n===== PREGUNTAS DE INFERENCIAS - RED BAYESIANA: ÉXITO VIDEOJUEGO INDIE 🎮 =====")


# 1. P(Éxito = Si)
# Probabilidad de Éxito del videojuego

print("\n1. P(Éxito):")
print("¿Cual es la probabilidad de éxito del videojuego indie?")
resultado_exito = inferencia.query(variables=['Éxito'])
print("Distribución completa (No éxito / Éxito):", resultado_exito.values)
prob_exito = resultado_exito.values[1] * 100
print(f"Probabilidad de éxito global del videojuego: {prob_exito:.2f}%")


# 2. P(Éxito = Si | Opiniones = Positivas)
# Probabilidad de Éxito dado que las opiniones son positivas


print("\n2. P(Éxito | Opiniones = Positivas):")
print("Cual es la probabilidad de éxito dado que las opiniones son positivas?")
resultado_exito_opinion = inferencia.query(variables=['Éxito'], evidence={'Opiniones': 1})
print("Distribución completa (No éxito / Éxito):", resultado_exito_opinion.values)
prob_exito_opinion = resultado_exito_opinion.values[1] * 100
print(f"Probabilidad de éxito dado que las opiniones son positivas: {prob_exito_opinion:.2f}%")


# 3. P(Opiniones = Positivas | EstrategiaMarketing = Efectiva, Género = Popular)
# Probabilidad de Opiniones Positivas dado Estrategia de Marketing Efectiva y Género Popular

print("\n3. P(Opiniones = Positivas | EstrategiaMarketing = Efectiva, Género = Popular):")
print("¿Cual es la probabilidad de opiniones positivas con una estrategia de marketing efectiva y un género popular?")
resultado_opinion = inferencia.query(variables=['Opiniones'], evidence={'EstrategiaMarketing': 1, 'Género': 1})
print("Distribución completa (Negativas / Positivas):", resultado_opinion.values)
prob_opinion_positiva = resultado_opinion.values[1] * 100
print(f"Probabilidad de opiniones positivas con marketing efectivo y género popular: {prob_opinion_positiva:.2f}%")


# 4. P(EstrategiaMarketing = Efectiva | Presupuesto = Alto, Experiencia = Alta)
# Probabilidad de Estrategia de Marketing Efectiva dado Presupuesto Alto y Experiencia Alta

print("\n4. P(EstrategiaMarketing = Efectiva | Presupuesto = Alto, Experiencia = Alta):")
print("¿Cual es la probabilidad de que la estrategia de marketing sea efectiva con presupuesto alto y experiencia alta?")
resultado_marketing = inferencia.query(variables=['EstrategiaMarketing'], evidence={'Presupuesto': 1, 'Experiencia': 1})
print("Distribución completa (No efectiva / Efectiva):", resultado_marketing.values)
prob_marketing_efectiva = resultado_marketing.values[1] * 100
print(f"Probabilidad de que la estrategia sea efectiva con presupuesto alto y experiencia alta: {prob_marketing_efectiva:.2f}%")


# 5. P(Éxito = Sí | Presupuesto = Alto, Experiencia = Alta, Género = Popular)
# Probabilidad de Éxito dado Presupuesto Alto, Experiencia Alta y Género Popular

print("\n5. P(Éxito = Sí | Presupuesto=Alto, Experiencia=Alta, Género=Popular):")
print("¿Cual es la probabilidad de éxito del videojuego con presupuesto alto, experiencia alta y género popular?")
resultado_exito_total = inferencia.query(
    variables=['Éxito'],
    evidence={'Presupuesto': 1, 'Experiencia': 1, 'Género': 1}
)
print("Distribución completa (No éxito / Éxito):", resultado_exito_total.values)
prob_exito_total = resultado_exito_total.values[1] * 100
print(f"Probabilidad de éxito total del videojuego con presupuesto alto, experiencia alta y género popular: {prob_exito_total:.2f}%")

