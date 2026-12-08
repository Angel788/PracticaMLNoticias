# Ejecutar Etapa III en Colab · FT-2 sin romper el test

Esta guía sirve para abrir el proyecto en Colab, revisar el notebook y completar **FT-2**
en GPU **sin volver a evaluar test**. El test ya se usó una vez para FT-1.

> Regla de oro: **FT-2 se entrena y se mide solo en dev**. Si FT-2 no supera a FT-1,
> no se toca test. Si lo supera, hay que hablarlo con el profesor: no se puede reutilizar
> test sin romper el protocolo.

---

## 0. Qué necesitas

- Cuenta de Google y Colab.
- La carpeta `PracticaML` (repo) en Drive o un ZIP.
- Runtime con GPU: **Entorno de ejecución → Cambiar tipo de entorno → T4 GPU**.

No necesitas subir los modelos de 550 MB para revisar el notebook: el notebook carga
resultados ya guardados. Solo se necesitan si vas a hacer inferencia desde la GUI.

---

## 1. Subir el proyecto a Colab

### Opción A: Drive (recomendada)

Sube la carpeta `PracticaML` a tu Drive, por ejemplo:

```text
Mi unidad/PracticaML/
```

En Colab:

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/PracticaML
```

### Opción B: ZIP

Sube `PracticaML.zip` al panel de archivos de Colab y descomprime:

```bash
!unzip -q PracticaML.zip -d /content
%cd /content/PracticaML
```

### Opción C: GitHub

Si el repo está publicado:

```bash
!git clone https://github.com/TU_USUARIO/TU_REPO.git
%cd TU_REPO
```

Comprueba que estás en la raíz correcta:

```python
!pwd
!ls
```

Debes ver `src/`, `results/`, `notebooks/` y `models/`.

---

## 2. No romper el torch de Colab

**No ejecutes** `pip install -r requirements-etapa3.txt` en Colab. Ese archivo fija
`torch==2.15.0+cpu`, pensado para la corrida local en CPU. En Colab ya hay un torch con
CUDA y no hay que reemplazarlo.

Instala solo lo que falta:

```bash
!pip install -q "transformers==5.27.0" "sentence-transformers==6.3.0" accelerate
```

Verifica la GPU:

```python
import torch
print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "sin GPU")
print("torch:", torch.__version__)
```

Si `CUDA` sale `False`, cambia el tipo de entorno a **T4 GPU** y reinicia.

---

## 3. Revisar el notebook

Abre:

```text
notebooks/10_etapa3_completo.ipynb
```

El notebook **no reentrena**: carga `results/etapa3`, `figures/` y
`models/etapa3/metadata.json`. Sirve para revisar Task A, Task B, la matriz de confusión,
los errores y la comparación.

Si solo quieres verlo, no ejecutes todas las celdas: los outputs ya están guardados.
Si le das “Run all”, asegúrate de estar en la raíz del proyecto.

---

## 4. Respaldar FT-1 antes de correr FT-2

`finetune.py --configs FT-2 --no-test` reescribe `ft_experiments.tsv` con solo FT-2.
Para no perder la fila de FT-1, haz un respaldo:

```bash
!cp results/etapa3/ft_experiments.tsv results/etapa3/ft_experiments_ft1_backup.tsv
```

Comprueba el respaldo:

```python
import pandas as pd
display(pd.read_csv("results/etapa3/ft_experiments_ft1_backup.tsv", sep="\t"))
```

Debe aparecer FT-1 con `dev_macro_f1 = 0.8262`.

---

## 5. Correr FT-2 solo en dev

```bash
!python -m src.etapa3.finetune --configs FT-2 --no-test
```

Qué hace:

- Entrena FT-2: `lr=5e-5`, `max_length=512`, batch 4 × 2, 4 épocas.
- Evalúa **solo dev**.
- **No evalúa test** y no escribe `test_evaluated.json`.
- Guarda checkpoints en `results/etapa3/checkpoints/FT-2/`.
- Escribe `ft_experiments.tsv` con la fila de FT-2.

En T4 tarda aproximadamente **10–20 minutos**; en CPU puede pasar de 2 horas.

Si hay `CUDA out of memory`:

- Cierra otras notebooks.
- Reinicia el entorno.
- Si sigue, baja `batch` a 2 y sube `grad_accum` a 4 en `src/etapa3/config.py`
  (documenta el cambio).

---

## 6. Fusionar FT-1 y FT-2 y seleccionar

Después de correr FT-2, ejecuta esta celda:

```python
import pandas as pd
from pathlib import Path

results = Path("results/etapa3")
ft1 = pd.read_csv(results / "ft_experiments_ft1_backup.tsv", sep="\t")
ft2 = pd.read_csv(results / "ft_experiments.tsv", sep="\t")

# Nos quedamos con una fila por configuración.
ft1 = ft1[ft1["experiment_id"] == "FT-1"]
ft2 = ft2[ft2["experiment_id"] == "FT-2"]
both = pd.concat([ft1, ft2], ignore_index=True)

# Selección: mejor dev; si la diferencia es < 1 punto, gana la longitud más corta.
both = both.sort_values(["dev_macro_f1", "max_length"], ascending=[False, True]).reset_index(drop=True)
best = both.iloc[0]
if len(both) > 1 and abs(float(both.iloc[0]["dev_macro_f1"]) - float(both.iloc[1]["dev_macro_f1"])) < 0.01:
    best = both.sort_values(["max_length", "dev_macro_f1"], ascending=[True, False]).iloc[0]

both["selected"] = both["experiment_id"].eq(best["experiment_id"])
both.to_csv(results / "ft_experiments.tsv", sep="\t", index=False)

print(both.to_string(index=False))
print("\nSeleccionada:", best["experiment_id"], "· dev macro-F1:", best["dev_macro_f1"])
```

---

## 7. Interpretar el resultado

### Caso 1: gana FT-1

Es el caso esperado si FT-2 no supera `0.8262`.

- No toques test.
- FT-1 sigue siendo la configuración seleccionada.
- Reporta FT-2 como **segunda configuración no seleccionada**, con su dev macro-F1.
- El test de FT-1 (0.8669) sigue siendo válido porque no se volvió a evaluar.

### Caso 2: gana FT-2

Aquí hay un problema de protocolo:

- Test ya se usó para FT-1.
- **No evalúes FT-2 en test** sin autorización: sería una segunda evaluación y el
  resultado dejaría de ser honesto.
- Repórtalo como: “FT-2 fue mejor en dev, pero no se evaluó en test porque el test ya
  estaba usado; se requiere un test limpio o una decisión del profesor”.
- Si el profesor autoriza un test nuevo, necesitas documentos held-out que no se hayan
  mirado; no sirve reutilizar los mismos 75.

---

## 8. Verificar que no se tocó test

```python
from pathlib import Path
guard = Path("results/etapa3/test_evaluated.json")
print("Guardia existe:", guard.exists())
print(guard.read_text() if guard.exists() else "No hay guardia")
```

No borres `test_evaluated.json` ni uses `--force-test`.

---

## 9. Actualizar documentos después de FT-2

Si FT-2 no gana:

- Añade su fila a `results/etapa3/ft_experiments.tsv` (el merge ya lo hace).
- Añade una línea en `results/etapa3/task_b_summary.md`:

```text
FT-2 (5e-5, 512) se entrenó y evaluó en dev; no superó a FT-1, por eso no se llevó a test.
```

- Actualiza el notebook si quieres que muestre las dos filas.
- No cambies el test de FT-1.

Si FT-2 gana:

- No inventes métricas de test.
- Deja constancia de la limitación y consulta al profesor.

---

## 10. Checklist

- [ ] Runtime con GPU T4.
- [ ] Proyecto en la raíz de Colab/Drive.
- [ ] No instalé `requirements-etapa3.txt` con el torch CPU.
- [ ] Verifiqué `torch.cuda.is_available() == True`.
- [ ] Respaldé `ft_experiments.tsv` como `ft_experiments_ft1_backup.tsv`.
- [ ] Corrí `FT-2 --no-test`.
- [ ] Fusioné FT-1 y FT-2 y marqué `selected`.
- [ ] No toqué `test_evaluated.json`.
- [ ] Documenté si FT-2 no ganó.

---

## 11. Comandos mínimos, resumidos

```bash
# En la raíz del proyecto, con GPU T4
!pip install -q "transformers==5.27.0" "sentence-transformers==6.3.0" accelerate

!cp results/etapa3/ft_experiments.tsv results/etapa3/ft_experiments_ft1_backup.tsv
!python -m src.etapa3.finetune --configs FT-2 --no-test
```

Y luego la celda de fusión de la sección 6.
