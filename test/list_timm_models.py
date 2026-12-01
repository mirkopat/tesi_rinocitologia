# src/list_timm_models.py
#
# SCOPO: Elenca i modelli di object detection disponibili nella libreria timm,
# con particolare attenzione a EfficientDet. Serve per verificare quali modelli
# sono disponibili prima di addestrarne uno.
#
# USO: python src/list_timm_models.py
# OUTPUT: stampa a video l'elenco dei modelli di detection trovati in timm
#
# AUTORE: Mirko Patruno
# DATA: Settembre 2026
import timm

print("🔍 Modelli disponibili in timm:")
print("=" * 50)

# Cerca tutti i modelli che contengono "det"
det_models = [m for m in timm.list_models() if 'det' in m.lower()]
print(f"\n📦 Modelli di object detection trovati: {len(det_models)}")
for m in sorted(det_models)[:20]:
    print(f"  - {m}")

# Cerca specificamente "efficientdet"
effdet_models = [m for m in timm.list_models() if 'efficientdet' in m.lower()]
print(f"\n📦 Modelli EfficientDet trovati: {len(effdet_models)}")
for m in sorted(effdet_models):
    print(f"  - {m}")

if len(effdet_models) == 0:
    print("\n⚠️ Nessun modello EfficientDet trovato in timm.")
    print("   Proviamo con il modulo effdet direttamente.")