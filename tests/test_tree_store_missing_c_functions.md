# TreeStore C API gaps found while porting `test_dict_store.py`

The new public-wrapper tests are in `test_tree_store.py`. The previous Python
implementation's suite is preserved in `test_tree_store_python.py`.

## Member byte windows

Resolved: `blosc2_tree_store_member_window()` is exposed by the Cython wrapper
as `member_window(key)`. It returns the byte offset and frame length of an
external member in a read-only B2Z archive, or `None` when no window is
available. Paths are interpreted relative to a view, as for the get operation.

Regression test: `test_member_window` (both formats), without an expected failure.

The wrapper should not inspect the private trie/persistence structs or build a
second ZIP index to obtain this information.

## Directory paths without a `.b2d` suffix

This needs an extension to existing functions, not a new symbol:
`blosc2_tree_store_new()`, `blosc2_tree_store_open()` and
`blosc2_tree_store_open_udio()` currently select the backend by suffix and reject
extensionless paths. To match DictStore, existing directories should be recognized
as directory stores and new extensionless paths should select directory storage.
`blosc2_tree_store_to_b2d()` likewise currently requires a `.b2d` destination.

Blocked test: `test_extensionless_store_is_a_directory`.

## ZIP compression handling in the existing open functions

Resolved: C ignores ZIP-compressed leaves and rejects a compressed `embed.b2e`.
Since the native rejection uses the generic file-open code, the Cython TreeStore
wrapper inspects the ZIP directory only after a failed open and translates this
case to `ValueError` with a `compressed embed.b2e` message. Other file-open errors
retain their native translation. This applies to normal, mmap and append opens.

Regression tests: `test_deflated_member_is_not_exposed_as_a_frame`,
`test_deflated_store_reports_compression` and
`test_open_error_is_not_misreported_as_compression`, without expected failures.

The extensionless-path gap still has a strict expected-failure test.
Export, subtree creation, threshold
management, metadata-based reconstruction of ObjectArray/BatchArray and creation
of an empty persistent store already have sufficient C primitives; they do not
need additional C functions. Persistent construction now exports an empty sparse
owner and reopens it read/write, avoiding the incomplete working-directory setup
in the native disk `new` path without changing C or maintaining private maps.
