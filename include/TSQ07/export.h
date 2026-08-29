/*!
 * Copyright (c) 2017-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2026 Root Digit LLC. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef TSQ07_INCLUDE_TSQ07_EXPORT_H_
#define TSQ07_INCLUDE_TSQ07_EXPORT_H_

/** Macros for exporting symbols in MSVC/GCC/CLANG **/

#ifdef __cplusplus
#define TSQ07_EXTERN_C extern "C"
#else
#define TSQ07_EXTERN_C
#endif


#ifdef _MSC_VER
#define TSQ07_EXPORT __declspec(dllexport)
#define TSQ07_C_EXPORT TSQ07_EXTERN_C __declspec(dllexport)
#else
#define TSQ07_EXPORT
#define TSQ07_C_EXPORT TSQ07_EXTERN_C
#endif

#endif  // TSQ07_INCLUDE_TSQ07_EXPORT_H_
