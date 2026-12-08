# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""``RecordBatch`` support: every column as an array, picked by a literal index."""

from __future__ import annotations

import functools

from llvmlite import ir
from numba import extending as nbext
from numba import types as nbt
from numba.core.datamodel.manager import DataModelManager
from numba.core.pythonapi import PythonAPI
from numba.core.typing.context import BaseContext as TypingContext

import pyarrow as pa

from .array import _array_type, _unbox_children_ll


class PyArrowBatchType(nbt.Type):
    """A ``RecordBatch``: its columns, each one an ArrowArray.

    ``batch.column(k)`` needs a literal *k*, because the columns need not
    share a type and Numba resolves the call at compile time.

    Parameters
    ----------
    field_types : tuple[pa.DataType, ...]
        Arrow type of each column.
    nullables : tuple[bool, ...]
        Whether each column may hold nulls.
    """

    def __init__(self, field_types: tuple[pa.DataType, ...],
                 nullables: tuple[bool, ...]) -> None:
        self.field_types = field_types
        self.n_columns = len(field_types)
        self._nullables = nullables
        self.column_types = tuple(_array_type(t, nullable)
                                  for t, nullable in zip(field_types, nullables))
        super().__init__(name=f'PyArrowBatch({len(field_types)})')

    @property
    def key(self) -> tuple:
        return (self.name, self.field_types, self._nullables)


@functools.cache
def _batch_type(field_types: tuple[pa.DataType, ...],
                nullables: tuple[bool, ...]) -> PyArrowBatchType:
    return PyArrowBatchType(field_types, nullables)


@nbext.typeof_impl.register(pa.RecordBatch)
def typeof_batch(val: pa.RecordBatch, c: TypingContext) -> PyArrowBatchType:
    if not val.num_columns:
        raise nbt.TypingError("a RecordBatch needs at least one column")
    return _batch_type(tuple(val.schema.types),
                       tuple(column.null_count != 0
                             for column in val.columns))


@nbext.register_model(PyArrowBatchType)
class BatchModel(nbext.models.StructModel):
    def __init__(self, dmm: DataModelManager, fe_type: PyArrowBatchType):
        super().__init__(dmm, fe_type, [
            ('columns', nbt.Tuple(fe_type.column_types)),
        ])


nbext.make_attribute_wrapper(PyArrowBatchType, 'columns', 'columns')


@nbext.overload_attribute(PyArrowBatchType, 'num_columns')
def batch_num_columns(batch):
    n_columns = batch.n_columns      # known at compile time

    def impl(batch):
        return n_columns

    return impl


@nbext.unbox(PyArrowBatchType)
def unbox_batch(typ: PyArrowBatchType, obj: ir.Value,
                c: PythonAPI) -> nbext.NativeValue:
    """Move every column's ArrowArray into the struct.

    Parameters
    ----------
    typ : PyArrowBatchType
        Numba type of the argument.
    obj : ir.Value
        The Python object to unbox.
    c : PythonAPI
        Numba's boxing and unboxing helpers.
    """
    model, is_error, cleanup = _unbox_children_ll(
        c, typ, obj, 'column', typ.column_types)
    return nbext.NativeValue(model._getvalue(), cleanup=cleanup,
                             is_error=is_error)


@nbext.overload(len)
def batch_len(batch):
    if not isinstance(batch, PyArrowBatchType):
        return

    def impl(batch):
        return batch.columns[0].length

    return impl


@nbext.overload_method(PyArrowBatchType, 'column')
def batch_column(batch, index):
    if not isinstance(index, nbt.IntegerLiteral):
        raise nbt.TypingError(
            "RecordBatch.column() needs a literal index, e.g. batch.column(0)")
    k = index.literal_value
    if not 0 <= k < batch.n_columns:
        raise nbt.TypingError(
            f"column {k} is out of range for a {batch.n_columns}-column batch")

    def impl(batch, index):
        return batch.columns[k]

    return impl
