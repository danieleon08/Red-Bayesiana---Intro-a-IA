from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# Se especifica que se utilizo IA generativa para el planteamiento del esquema u orden que se iba a seguir para construir el modelo.
# En cuanto la colocación de las probailidades, variables y dependencias del modelos se hizo de manera manual basandonos en lo planteado en el documento.

# 1. Definir el grafo Bayesiano y sus respectivas dependencias

print("\n PASO 1: DEFINICIÓN DEL GRAFO BAYESIANO")
print("-----------------------------------------------------")
print("Definiendo las dependencias entre variables:")
print("• Carga académica, Horas de sueño, Relaciones sociales → Salud mental")
print("• Apoyo docente → Promedio académico")
print("• Salud mental, Promedio académico → Satisfacción general")

modelo = DiscreteBayesianNetwork([
    ('CargaAcademica', 'SaludMental'),
    ('HorasSueño', 'SaludMental'),
    ('RelacionesSociales', 'SaludMental'),
    ('ApoyoDocente', 'SaludMental'),
    ('ApoyoDocente', 'PromedioAcademico'),
    ('SaludMental', 'SatisfacciónGeneral'),
    ('PromedioAcademico', 'SatisfacciónGeneral')
])


#Aca se utilizo Ia generativa para imprimir el resumen del grafo
print(f"\nGrafo bayesiano creado con {len(modelo.nodes())} nodos y {len(modelo.edges())} aristas")
print(f"Nodos: {list(modelo.nodes())}")
print(f"Aristas: {list(modelo.edges())}")

# 2. Definir las Tablas de Probabilidad (CPDs)

print("\nPASO 2: DEFINICIÓN DE TABLAS DE PROBABILIDAD")
print("-----------------------------------------------------")

#  Variables raíz
print("\n VARIABLES RAÍZ (Sin dependencias):")
print("Creando tablas de probabilidad para variables independientes...")

tabla_carga = TabularCPD('CargaAcademica', 2, [[0.40], [0.60]])  # 0=Alta, 1=Baja
print(f" Carga académica: P(Alta)={0.40:.2f}, P(Baja)={0.60:.2f}")

tabla_sueño = TabularCPD('HorasSueño', 2, [[0.50], [0.50]])  # 0=Suficientes, 1=Insuficientes
print(f" Horas de sueño: P(Suficientes)={0.50:.2f}, P(Insuficientes)={0.50:.2f}")

tabla_relaciones = TabularCPD('RelacionesSociales', 2, [[0.65], [0.35]])  # 0=Positivas, 1=Negativas
print(f" Relaciones sociales: P(Positivas)={0.65:.2f}, P(Negativas)={0.35:.2f}")

tabla_apoyo = TabularCPD('ApoyoDocente', 2, [[0.70], [0.30]])  # 0=Adecuado, 1=Limitado
print(f" Apoyo docente: P(Adecuado)={0.70:.2f}, P(Limitado)={0.30:.2f}")


print("\n Tabla Salud Mental:")
print("   Condiciones: (CargaAcademica, HorasSueño, RelacionesSociales, ApoyoDocente)")
print("   Estados posibles: Buena / Mala")

tabla_salud = TabularCPD(
    variable='SaludMental',
    variable_card=2,
    values=[
        # P(Salud=Buena) / P(Salud=Mala)
        [0.1, 0.25, 0.25, 0.5, 0.25, 0.5, 0.5, 0.75,
         0.25, 0.5, 0.5, 0.75, 0.5, 0.75, 0.75, 0.93],
        [0.9, 0.75, 0.75, 0.5, 0.75, 0.5, 0.5, 0.25,
         0.75, 0.5, 0.5, 0.25, 0.5, 0.25, 0.25, 0.07]
        
    ],
    evidence=['CargaAcademica', 'HorasSueño', 'RelacionesSociales', 'ApoyoDocente'],
    evidence_card=[2, 2, 2, 2]
)

print("\n Tabla Salud Mental:")
print("   Condiciones: (CargaAcademica, HorasSueño, RelacionesSociales, ApoyoDocente)")
print("   P(Buena | Alta, Insuficientes, Negativas, Limitado) = 0.10   P(Mala) = 0.90")
print("   P(Buena | Alta, Insuficientes, Negativas, Adecuado) = 0.25   P(Mala) = 0.75")
print("   P(Buena | Alta, Insuficientes, Positivas, Limitado) = 0.25   P(Mala) = 0.75")
print("   P(Buena | Alta, Insuficientes, Positivas, Adecuado) = 0.50   P(Mala) = 0.50")
print("   P(Buena | Alta, Suficientes, Negativas, Limitado) = 0.25   P(Mala) = 0.75")
print("   P(Buena | Alta, Suficientes, Negativas, Adecuado) = 0.50   P(Mala) = 0.50")
print("   P(Buena | Alta, Suficientes, Positivas, Limitado) = 0.50   P(Mala) = 0.50")
print("   P(Buena | Alta, Suficientes, Positivas, Adecuado) = 0.75   P(Mala) = 0.25")
print("   P(Buena | Baja, Insuficientes, Negativas, Limitado) = 0.25   P(Mala) = 0.75")
print("   P(Buena | Baja, Insuficientes, Negativas, Adecuado) = 0.50   P(Mala) = 0.50")
print("   P(Buena | Baja, Insuficientes, Positivas, Limitado) = 0.50   P(Mala) = 0.50")
print("   P(Buena | Baja, Insuficientes, Positivas, Adecuado) = 0.75   P(Mala) = 0.25")
print("   P(Buena | Baja, Suficientes, Negativas, Limitado) = 0.50   P(Mala) = 0.50")
print("   P(Buena | Baja, Suficientes, Negativas, Adecuado) = 0.75   P(Mala) = 0.25")
print("   P(Buena | Baja, Suficientes, Positivas, Limitado) = 0.75   P(Mala) = 0.25")
print("   P(Buena | Baja, Suficientes, Positivas, Adecuado) = 0.93   P(Mala) = 0.07")





print("\n Tabla Promedio Academico:")
print("   Condiciones: (ApoyoDocente)")
print("   Estados posibles: Alto / Bajo")

tabla_promedio = TabularCPD(
    variable='PromedioAcademico',
    variable_card=2,
    values=[
        [0.85, 0.5],  # P(Alto)
        [0.15, 0.5]   # P(Bajo)
    ],
    evidence=['ApoyoDocente'],
    evidence_card=[2]
)

print("\n   P(Promedio=Alto | ApoyoDocente):")
print("   P(Alto | Adecuado) = 0.85   P(Bajo) = 0.15")
print("   P(Alto | Limitado) = 0.50   P(Bajo) = 0.50")



print("\n Tabla Satisfacción General:")
print("   Condiciones: (SaludMental, PromedioAcademico)")
print("   Estados posibles: Alta / Baja")

tabla_satisfaccion = TabularCPD(
    variable='SatisfacciónGeneral',
    variable_card=2,
    values=[
        [0.9, 0.65, 0.55, 0.2],  # P(Alta)
        [0.1, 0.35, 0.45, 0.8]   # P(Baja)
    ],
    evidence=['SaludMental', 'PromedioAcademico'],
    evidence_card=[2, 2]
)

print("\n   P(Satisfacción=Alta | SaludMental, PromedioAcadémico):")
print("   P(Alta | Buena, Alto) = 0.90   P(Baja) = 0.10")
print("   P(Alta | Buena, Bajo) = 0.65   P(Baja) = 0.35")
print("   P(Alta | Mala, Alto) = 0.55   P(Baja) = 0.45")
print("   P(Alta | Mala, Bajo) = 0.20   P(Baja) = 0.80")


# 3. Agregar tablas al modelo

modelo.add_cpds(
    tabla_carga, tabla_sueño, tabla_relaciones, tabla_apoyo,
    tabla_salud, tabla_promedio, tabla_satisfaccion
)


# 4. Validar el modelo

assert modelo.check_model(), "Error: la red no es válida"



# 5. Crear el objeto de inferencia

inferencia = VariableElimination(modelo)
print(" Modelo de inferencia creado exitosamente")


# 6. Consultas de inferencia ( 5 preguntas de inferencia )


print("\n===== PREGUNTAS DE INFERENCIAS - RED BAYESIANA: BIENESTAR ACADÉMICO 🎓 =====")

# 1. P(SaludMental)
print("\n1. P(Salud Mental):")
resultado_salud = inferencia.query(variables=['SaludMental'])
print("Distribución completa (Buena / Mala):", resultado_salud.values)
prob_salud_buena = resultado_salud.values[0] * 100
print(f"Probabilidad de tener buena salud mental: {prob_salud_buena:.2f}%")

# 2. P(PromedioAcadémico = Alto)
print("\n2. P(Promedio Académico = Alto):")
resultado_promedio = inferencia.query(variables=['PromedioAcademico'])
print("Distribución completa (Alto / Bajo):", resultado_promedio.values)
prob_promedio_alto = resultado_promedio.values[0] * 100
print(f"Probabilidad de obtener un promedio alto: {prob_promedio_alto:.2f}%")

# 3. P(SatisfacciónGeneral = Alta)
print("\n3. P(Satisfacción General = Alta):")
resultado_satisfaccion = inferencia.query(variables=['SatisfacciónGeneral'])
print("Distribución completa (Alta / Baja):", resultado_satisfaccion.values)
prob_satisfaccion_alta = resultado_satisfaccion.values[0] * 100
print(f"Probabilidad de satisfacción académica alta: {prob_satisfaccion_alta:.2f}%")

# 4. P(SatisfacciónGeneral = Alta | SaludMental = Buena)
print("\n4. P(Satisfacción General = Alta | Salud Mental = Buena):")
resultado_satisf_salud = inferencia.query(
    variables=['SatisfacciónGeneral'],
    evidence={'SaludMental': 0}  # 0 = Buena
)
print("Distribución completa (Alta / Baja):", resultado_satisf_salud.values)
prob_satisf_salud = resultado_satisf_salud.values[0] * 100
print(f"Probabilidad de satisfacción alta dado buena salud mental: {prob_satisf_salud:.2f}%")

# 5. P(SatisfacciónGeneral = Alta | CargaAcadémica=Baja, HorasSueño=Suficientes, ApoyoDocente=Adecuado)
print("\n6. P(SatisfacciónGeneral = Alta | CargaAcadémica=Baja, HorasSueño=Suficientes, ApoyoDocente=Adecuado):")

resultado_pregunta = inferencia.query(
    variables=['SatisfacciónGeneral'],
    evidence={'CargaAcademica': 0, 'HorasSueño': 1, 'ApoyoDocente': 1 }  # 0=Baja, 1=Suficientes, 1=Adecuado
)

print("Distribución completa (Alta / Baja):", resultado_pregunta.values)

prob_satisf_alta = resultado_pregunta.values[0] * 100
print(f"Probabilidad de satisfacción alta con carga baja, sueño suficiente y apoyo adecuado: {prob_satisf_alta:.2f}%")

