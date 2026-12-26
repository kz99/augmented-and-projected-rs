#pragma once
#include "field_extension.hpp"
struct Arithmetic {
  Field field;
  J64Field subfield{field};
  NativeExtension extension{field, subfield};
};

inline const Arithmetic &arithmetic() {
  static const Arithmetic instance;
  return instance;
}
