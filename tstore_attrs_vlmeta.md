# TreeStore: CTable, `attrs` y `vlmeta`

Este documento describe cómo la implementación Python de `TreeStore` maneja
dos características que añade sobre `DictStore`:

1. Las `CTable` como valores de nivel superior, almacenadas inline dentro del
   árbol.
2. Los atributos (`attrs`/`vlmeta`) de la raíz y de cada subárbol.

`TreeStore` hereda de `DictStore`, por lo que ambos comparten el contenedor
externo, la selección B2D/B2Z, el EmbedStore y las reglas generales de
persistencia. La información específica de TreeStore se superpone a esa base;
no introduce un formato de archivo separado.

## CTable como objeto inline

### Representación física

Al asignar una tabla:

```python
tree["/measurements"] = table
```

`TreeStore.__setitem__` reconoce el tipo `CTable` y delega en
`_set_ctable_object`. La tabla se guarda mediante `CTable._save_to_treestore`
y el backend `TreeStoreTableStorage`, definido en `ctable_storage.py`.

Los componentes de la tabla se escriben bajo la ruta raíz de la clave. Para
`/measurements`, la estructura lógica incluye, entre otros, el manifiesto
`/measurements/_meta` y los datos de las columnas. Los archivos de columnas se
registran en el `map_tree` del store externo; otros componentes, como los
índices, pueden ocupar directorios dentro de esa misma raíz. Así, la CTable y
el resto de los datos se empaquetan juntos al cerrar o serializar el
TreeStore: no se crea un ZIP ni un DictStore anidado por tabla.

Si la CTable parte de una vista con `base`, `_save_to_treestore` crea primero
una copia compacta y guarda esa copia. En los demás casos usa directamente el
backend inline.

### Registro de objetos

Después de guardar sus componentes, TreeStore registra la raíz en
`_object_registry`, almacenado como vlmeta del SChunk del EmbedStore. Una
entrada identifica, por ejemplo, la ruta `/measurements`, el tipo `ctable`, la
versión y el layout `inline-tree-subtree`.

El registro permite distinguir un objeto lógico de sus archivos físicos. Para
stores anteriores al registro, `_probe_object_info` busca el manifiesto
`<raíz>/_meta` y comprueba su vlmeta `kind` como mecanismo de compatibilidad.

### Lectura y mutaciones

Al evaluar `tree["/measurements"]`, `TreeStore.__getitem__` comprueba primero si
la clave es una raíz de objeto. Para una CTable, llama a
`CTable._open_from_treestore`, que crea un backend no propietario del TreeStore
y abre los componentes bajo esa raíz. La clave lógica aparece como un solo
valor; las columnas y manifiestos internos no se exponen como entradas
normales.

La raíz debe estar libre para insertar una CTable: TreeStore rechaza la
asignación si ya hay un valor, un objeto, hijos estructurales o si la ruta cae
dentro de otro objeto. No se reemplaza una CTable silenciosamente; primero hay
que borrarla. Tampoco se pueden editar sus claves internas mediante la
interfaz normal del árbol.

Al borrar una raíz CTable, `_delete_object_subtree` elimina sus entradas del
`map_tree`, los valores embebidos bajo esa ruta, los archivos y directorios
residuales de la tabla, y el registro del objeto.

TreeStore conserva handles de CTable abiertos en `_inline_handles`. Al cerrar
el TreeStore, da la oportunidad de cerrarse a esos handles antes de delegar
en `DictStore.close()` para persistir el contenedor. Si un handle falla al
cerrarse, el error se propaga después de intentar cerrar los demás y el store.
`discard()` sigue la ruta de descarte para el TreeStore y sus handles.

## `attrs` y `vlmeta` por ámbito

`TreeStore.attrs` es un alias de `TreeStore.vlmeta`. La raíz y cada vista de
subárbol tienen un SChunk independiente que actúa como carrier de metadatos:

| Ámbito | Clave interna |
| --- | --- |
| Raíz | `/__vlmeta__` |
| Subárbol `/group` | `/group/__vlmeta__` |
| Subárbol `/group/child` | `/group/child/__vlmeta__` |

Estas claves internas no son claves de usuario. TreeStore las oculta al
acceder al mapping: una búsqueda directa de `__vlmeta__` falla, y el carrier
no aparece como entrada en `keys()`. En cambio, un grupo que solo tenga
metadatos continúa siendo visible como nodo estructural.

### Obtención y creación diferida

Cada acceso a `vlmeta` traduce el `subtree_path` actual a una de las claves
internas anteriores. Si el carrier ya existe, se carga usando los métodos de
`DictStore` para obtener una vista fresca. Si no existe, se crea un SChunk
vacío en memoria. No se persiste solo por leer la propiedad.

La propiedad devuelve un `vlmetaProxy` sobre el vlmeta del SChunk. Este proxy
implementa una interfaz de mapping y además permite:

```python
tree.vlmeta[:]  # Obtener todos los metadatos como dict
tree.vlmeta[:] = {"x": 1}  # Asignar varios metadatos
tree.attrs["owner"] = "ds"
```

La asignación con `[:]` fusiona/actualiza los elementos indicados y persiste
una vez al terminar. Las claves y valores del resultado se leen desde el
vlmeta subyacente; el acceso masivo devuelve un `dict`.

### Persistencia de las modificaciones

Modificar el vlmeta del SChunk en memoria no actualiza automáticamente la copia
serializada que el DictStore conserva en una de sus capas. Por eso el proxy
persiste tras cada escritura o borrado:

1. En la primera escritura, si aún no existe el carrier, lo inserta mediante
   `DictStore.__setitem__` directamente. Esto evita que TreeStore interprete
   `__vlmeta__` como una clave ordinaria o aplique su validación de nodos.
2. Si el carrier está externalizado, `_persist_vlmeta` vuelve a escribir su
   cframe en el archivo asociado al `map_tree`.
3. Si está en el EmbedStore, elimina y vuelve a asignar la entrada para
   refrescar la copia serializada del objeto.

La elección entre embedding y archivo externo sigue las reglas heredadas de
DictStore, incluido su `threshold`; no se mantiene un archivo de metadatos
especial fuera del árbol.

### Vistas de subárbol y modo de solo lectura

`get_subtree()` crea otra vista TreeStore que comparte el estado y el
almacenamiento del padre, pero cambia `subtree_path`. Por eso
`subtree.attrs` resuelve a su propio carrier y no al de la raíz. Los cambios
persisten en el mismo contenedor, pero las claves de metadatos de cada ámbito
son independientes.

El proxy rechaza las escrituras y los borrados cuando el store está abierto en
modo `r`. Las lecturas, la iteración y `[:]` siguen disponibles.

## Archivos de implementación relevantes

- `src/blosc2/tree_store.py`: despacho de CTable, registro de objetos, vistas
  de subárbol y proxy de vlmeta.
- `src/blosc2/ctable.py`: `_save_to_treestore` y `_open_from_treestore`.
- `src/blosc2/ctable_storage.py`: backend físico `TreeStoreTableStorage`.
- `tests/test_tree_store.py`: pruebas de CTable inline, atributos y persistencia
  de vlmeta en raíz y subárboles.
