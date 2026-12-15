
#ifndef OP_HOST_GateGateUpAct_TILING_H
#define OP_HOST_GateGateUpAct_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GateGateUpActTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, size);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GateGateUpAct, GateGateUpActTilingData)
}

#endif // OP_HOST_GateGateUpAct_TILING_H
