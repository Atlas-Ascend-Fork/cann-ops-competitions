#ifndef OP_HOST_GATE_GATE_UP_ACT_TILING_H
#define OP_HOST_GATE_GATE_UP_ACT_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GateGateUpActTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalLength);
TILING_DATA_FIELD_DEF(uint32_t, tileLen);
TILING_DATA_FIELD_DEF(uint32_t, numTiles);
TILING_DATA_FIELD_DEF(uint32_t, tailLen);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GateGateUpAct, GateGateUpActTilingData)
} // namespace optiling

#endif // OP_HOST_GATE_GATE_UP_ACT_TILING_H