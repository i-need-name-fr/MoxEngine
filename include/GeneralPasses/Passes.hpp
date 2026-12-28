#pragma once
#include "mIndirectPass.hpp"
#include "mDeferredPass.hpp"
#include "mCSMPass.hpp"
#include "mRTPass.hpp"
#include "ForwardPlus.hpp"
#include "../moxNode/ComputeNode.hpp"
#include "../moxSourceCluster/RSP.hpp"

// the light
#include "RayTracing.hpp"
#include "PathTracing.hpp"

// the denoisers
#include "BF.hpp"
// ReBLUR and ReLAX are ComputeNode too ( see Core.hpp ) : ReBLUR has the push constant ( 0 : the diffuse signal , 1 : the indirect one )
namespace mox
{
namespace Passes
{
    using ReBLURNode = ComputeNodeT<std::uint32_t>;
    using pReBLURNode = std::shared_ptr<ReBLURNode>;
}
}

#include "Volumentric.hpp"
#include "PostProcess.hpp"
#include "DLSSPass.hpp"
#include "GUIPass.hpp"
#include "NRCTrain.hpp"
#include "NRCBack.hpp"
#include "NRCApply.hpp"
#include "NKPDTrain.hpp"
#include "NKPDBack.hpp"
#include "NKPDApply.hpp"
#include "RayTracingIndirect.hpp"
#include "PathTracingIndirect.hpp"
#include "JDUTrain.hpp"
#include "JDUBack.hpp"
#include "JDUapply.hpp"
#include "MUDPass.hpp"
#include "MUDBackstep.hpp"
#include "SWAMPPass.hpp"
#include "SWAMPOutputPass.hpp"
#include "SWAMPBackstep.hpp"

#include "MOSSAllocation.hpp"
