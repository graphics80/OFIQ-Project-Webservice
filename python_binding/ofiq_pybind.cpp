/**
 * @file ofiq_pybind.cpp
 *
 * @brief Pybind11 wrapper for the OFIQ face image quality library.
 *
 * Exposes two Python-callable functions:
 *   - initialize(config_dir, config_filename)
 *   - assess_image_bytes(image_bytes) -> dict
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <magic_enum.hpp>

#include "ofiq_lib.h"
#include "ofiq_structs.h"
#include "image_io.h"

#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace py = pybind11;

static std::shared_ptr<OFIQ::Interface> g_impl;
static std::mutex g_mutex;

void initialize(const std::string& configDir, const std::string& configFilename)
{
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(g_mutex);

    g_impl = OFIQ::Interface::getImplementation();
    auto status = g_impl->initialize(configDir, configFilename);
    if (status.code != OFIQ::ReturnCode::Success)
    {
        g_impl.reset();
        throw std::runtime_error(
            "OFIQ initialization failed (code " +
            std::to_string(static_cast<int>(status.code)) + "): " + status.info);
    }
}

py::dict assess_image_bytes(const py::bytes& data)
{
    // Extract a zero-copy view of the bytes while GIL is held, then copy
    // into the vector that readImageFromByteArray expects.
    const char* ptr = PyBytes_AS_STRING(data.ptr());
    const Py_ssize_t len = PyBytes_GET_SIZE(data.ptr());
    const std::vector<unsigned char> buf(
        reinterpret_cast<const unsigned char*>(ptr),
        reinterpret_cast<const unsigned char*>(ptr) + len);

    // Release GIL for the heavy C++ work
    int returnCode;
    std::string returnInfo;
    int16_t bbXleft, bbYtop, bbWidth, bbHeight;

    struct MeasureEntry
    {
        std::string_view name;  // points to static magic_enum storage
        double rawScore;
        double scalar;
        int code;
    };
    std::vector<MeasureEntry> measureEntries;

    {
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(g_mutex);

        if (!g_impl)
        {
            throw std::runtime_error("OFIQ not initialized. Call initialize() first.");
        }

        OFIQ::Image image;
        auto readStatus = OFIQ_LIB::readImageFromByteArray(buf, image);
        if (readStatus.code != OFIQ::ReturnCode::Success)
        {
            throw std::runtime_error("Image decoding failed: " + readStatus.info);
        }

        OFIQ::FaceImageQualityAssessment assessments;
        auto status = g_impl->vectorQuality(image, assessments);

        returnCode = static_cast<int>(status.code);
        returnInfo = status.info;

        if (status.code == OFIQ::ReturnCode::FaceDetectionError)
        {
            throw std::runtime_error("No face detected in image: " + status.info);
        }
        if (status.code != OFIQ::ReturnCode::Success
            && status.code != OFIQ::ReturnCode::QualityAssessmentError)
        {
            throw std::runtime_error(
                "Quality assessment failed (code " +
                std::to_string(returnCode) + "): " + status.info);
        }

        bbXleft = assessments.boundingBox.xleft;
        bbYtop = assessments.boundingBox.ytop;
        bbWidth = assessments.boundingBox.width;
        bbHeight = assessments.boundingBox.height;

        measureEntries.reserve(assessments.qAssessments.size());
        for (const auto& [measure, qResult] : assessments.qAssessments)
        {
            measureEntries.push_back({
                magic_enum::enum_name(measure),
                qResult.rawScore,
                qResult.scalar,
                static_cast<int>(qResult.code)
            });
        }
    }
    // GIL re-acquired here — safe to create Python objects

    py::dict result;
    result["return_code"] = returnCode;
    result["return_info"] = returnInfo;

    py::dict bbox;
    bbox["xleft"] = bbXleft;
    bbox["ytop"] = bbYtop;
    bbox["width"] = bbWidth;
    bbox["height"] = bbHeight;
    result["bounding_box"] = bbox;

    py::dict measures;
    for (const auto& entry : measureEntries)
    {
        py::dict m;
        m["raw_score"] = entry.rawScore;
        m["scalar"] = entry.scalar;
        m["code"] = entry.code;
        measures[py::cast(entry.name)] = m;
    }
    result["measures"] = measures;

    return result;
}

PYBIND11_MODULE(ofiq_pybind, m)
{
    m.doc() = "OFIQ face image quality assessment — Python binding";

    m.def("initialize", &initialize,
          py::arg("config_dir"), py::arg("config_filename"),
          "Initialize the OFIQ library. Must be called once before assess_image_bytes().");

    m.def("assess_image_bytes", &assess_image_bytes,
          py::arg("image_bytes"),
          "Assess face image quality from raw image bytes (JPEG/PNG/BMP). "
          "Returns a dict with 'bounding_box', 'measures', 'return_code', 'return_info'.");
}
