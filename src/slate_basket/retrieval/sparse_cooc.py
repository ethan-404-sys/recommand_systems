"""Catalog-width-free co-occurrence aggregation for shared retrieval."""

from collections.abc import Sequence

import numpy as np
from scipy import sparse


def _sum_csr_rows(rows: sparse.csr_matrix) -> sparse.csr_matrix:
    # Ascending column IDs match dense flatnonzero input to argpartition,
    # including ties at the co-occurrence shortlist boundary.
    values = rows.data
    if values.dtype.kind == "f":
        # CSR's duplicate reduction can reorder addends. For floats, compress
        # column IDs but add in observed-row order, as the dense sum does.
        rows.sum_duplicates()
        cols, positions = np.unique(rows.indices, return_inverse=True)
        totals = np.zeros(len(cols), dtype=rows.dtype)
        np.add.at(totals, positions, rows.data)
        union = sparse.csr_matrix((totals, cols, [0, len(cols)]), shape=(1, rows.shape[1]))
    else:
        # Match NumPy's integer sum promotion before reducing duplicate entries.
        values = values.astype(np.result_type(values.dtype, np.uintp if values.dtype.kind == "u" else np.intp),
                               copy=False)
        union = sparse.csr_matrix((values, rows.indices, [0, rows.nnz]), shape=(1, rows.shape[1]))
        union.sum_duplicates()
    union.data[union.data <= 0] = 0
    union.eliminate_zeros()
    return union


def positive_cooc_sums(matrix, observed: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return positive row sums as sorted item IDs and float32 values."""
    if sparse.issparse(matrix):
        union = _sum_csr_rows(matrix.tocsr()[list(observed)])
        vals = union.data.astype(np.float32)
        keep = vals > 0
        return union.indices[keep], vals[keep]
    total = matrix[list(observed)].sum(axis=0)
    if sparse.issparse(total):
        # Legacy H&M adapter; native CSR no longer needs a wrapper.
        coo = total.tocoo()
        return coo.col, coo.data.astype(np.float32)
    vals = np.asarray(total).ravel().astype(np.float32)
    ids = np.flatnonzero(vals > 0)
    return ids, vals[ids]


class _HMSparseRows:
    """Legacy row-sum API retained for existing H&M imports."""

    def __init__(self, rows: sparse.csr_matrix):
        self.rows = rows

    def sum(self, axis: int) -> sparse.csr_matrix:
        if axis != 0:
            raise ValueError("H&M co-occurrence adapter only sums over observed items")
        return _sum_csr_rows(self.rows)


class _HMSparseCooc:
    """Legacy indexing adapter; new callers pass the matrix directly."""

    def __init__(self, matrix: sparse.csr_matrix):
        self.matrix = matrix

    def __getitem__(self, observed: list[int]) -> _HMSparseRows:
        return _HMSparseRows(self.matrix[observed])
