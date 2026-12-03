//! Native TIRx frontend analysis.

use std::cell::RefCell;

use tvm_tirx::sym::Analyzer;
use tvm_tirx::ir::{Expr, Var};

use tvm_tirx::tvm_ffi::Map;

pub mod buffers;
pub mod cuda_arch;
pub mod expression_bindings;
pub mod frontend;
pub mod launch_limits;
pub mod layout;
pub mod memory;
pub mod pointer_targets;
pub mod shapes;
pub mod topology;
pub mod util;
pub mod vector;

use self::layout::LayoutInfo;
use self::util::{as_buffer, buffer_ref, AResult, IdMap};
use crate::schema::Schema;

/// Per-analysis services: the exported tables, one TVM analyzer, the
/// per-buffer layout inspection cache for one transpile and the
/// decoded call payload cache.
pub struct Ctx<'a> {
    pub schema: &'a Schema,
    pub analyzer: Analyzer,
    layouts: RefCell<IdMap<LayoutInfo>>,
    /// Byte offsets of declared views from their storage roots.
    view_byte_offsets: RefCell<IdMap<Expr>>,
    /// Source spans of declared views, to locate a provably invalid one.
    view_spans: RefCell<IdMap<util::Json>>,
    pub decoding: crate::decode::Cache,
}

impl<'a> Ctx<'a> {
    pub fn new(schema: &'a Schema) -> AResult<Self> {
        Ok(Self {
            schema,
            analyzer: Analyzer::new(),
            layouts: RefCell::new(IdMap::default()),
            view_byte_offsets: RefCell::new(IdMap::default()),
            view_spans: RefCell::new(IdMap::default()),
            decoding: crate::decode::Cache::default(),
        })
    }

    pub fn inspect_layout(
        &self,
        buffer: &Var,
        bindings: &Map<Var, Expr>,
    ) -> AResult<LayoutInfo> {
        let key = buffer_ref(buffer);
        if let Some(cached) = self.layouts.borrow().get(&key) {
            return Ok(cached.clone());
        }
        let byte_offset = self.view_byte_offsets.borrow().get(&key).cloned();
        let info = layout::inspect_buffer_layout(
            self.schema,
            &self.analyzer,
            buffer,
            bindings,
            byte_offset,
        )
        .map_err(|failure| match failure {
            util::Failure::InvalidKernel {
                message,
                span: None,
            } => util::Failure::InvalidKernel {
                message,
                span: self.view_spans.borrow().get(&key).cloned(),
            },
            failure => failure,
        })?;
        self.layouts.borrow_mut().insert(key, info.clone());
        Ok(info)
    }

    /// Record the view byte offsets `bindings` declare, for layout inspection.
    pub fn record_tensor_decls(&self, bindings: &buffers::BufferBindings) -> AResult<()> {
        let mut offsets = self.view_byte_offsets.borrow_mut();
        let mut spans = self.view_spans.borrow_mut();
        for (view, _) in &bindings.declarations {
            if let Some(span) = bindings.declaration_spans.get(&buffer_ref(view)) {
                spans.set(buffer_ref(view), span.clone());
            }
        }
        for (view, _) in &bindings.declarations {
            // A view rooted at a pointer is addressed by evaluating its data
            // expression, which already carries every offset to that pointer.
            if as_buffer(&bindings.storage_key(view)?).is_none() {
                continue;
            }
            if let Some(offset) = bindings.root_byte_offset(view)? {
                offsets.insert(buffer_ref(view), offset);
            }
        }
        Ok(())
    }
}

/// Operands of a bound binary expression node.
pub fn topology_operands(
    node: &tvm_tirx::tvm_ffi::object::ObjectRef,
) -> Option<(
    tvm_tirx::tvm_ffi::object::ObjectRef,
    tvm_tirx::tvm_ffi::object::ObjectRef,
)> {
    use tvm_tirx::ir::prim::{
        AddObj, AndObj, DivObj, EQObj, FloorDivObj, FloorModObj, GEObj, GTObj, LEObj, LTObj, MaxObj,
        MinObj, ModObj, MulObj, NEObj, OrObj, SubObj,
    };
    use tvm_tirx::tvm_ffi::ObjectRefCore;
    macro_rules! binary {
        ($($obj:ty),*) => {
            $(if let Some(binary) = node.downcast_ref::<$obj>() {
                return Some((util::oref(binary.a.clone()), util::oref(binary.b.clone())));
            })*
        };
    }
    binary!(
        AddObj,
        SubObj,
        MulObj,
        DivObj,
        ModObj,
        FloorDivObj,
        FloorModObj,
        MinObj,
        MaxObj,
        LTObj,
        LEObj,
        GTObj,
        GEObj,
        EQObj,
        NEObj,
        AndObj,
        OrObj
    );
    None
}
