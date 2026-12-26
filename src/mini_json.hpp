#pragma once

#include <cctype>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace mini_json {

struct Value;
using Object = std::unordered_map<std::string, Value>;
using Array = std::vector<Value>;

struct Value {
    std::variant<std::nullptr_t, bool, double, int64_t, std::string, Array, Object> data;

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_object() const { return std::holds_alternative<Object>(data); }
    bool is_array() const { return std::holds_alternative<Array>(data); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }

    const Object& as_object() const { return std::get<Object>(data); }
    const Array& as_array() const { return std::get<Array>(data); }
    const std::string& as_string() const { return std::get<std::string>(data); }

    int64_t as_i64() const {
        if (auto p = std::get_if<int64_t>(&data)) return *p;
        if (auto p = std::get_if<double>(&data)) return static_cast<int64_t>(*p);
        throw std::runtime_error("JSON value is not numeric");
    }

    uint64_t as_u64() const {
        return static_cast<uint64_t>(as_i64());
    }

    double as_double() const {
        if (auto p = std::get_if<double>(&data)) return *p;
        if (auto p = std::get_if<int64_t>(&data)) return static_cast<double>(*p);
        throw std::runtime_error("JSON value is not numeric");
    }

    const Value& at(const std::string& key) const {
        const auto& obj = as_object();
        auto it = obj.find(key);
        if (it == obj.end()) throw std::runtime_error("Missing JSON key: " + key);
        return it->second;
    }

    bool contains(const std::string& key) const {
        return is_object() && as_object().count(key) > 0;
    }
};

class Parser {
public:
    explicit Parser(std::string_view src) : s_(src) {}

    Value parse() {
        skip_ws();
        Value v = parse_value();
        skip_ws();
        return v;
    }

private:
    std::string_view s_;
    size_t pos_ = 0;

    char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }
    char get() { return pos_ < s_.size() ? s_[pos_++] : '\0'; }

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    Value parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return Value{parse_string()};
        if (c == 't') { expect("true"); return Value{true}; }
        if (c == 'f') { expect("false"); return Value{false}; }
        if (c == 'n') { expect("null"); return Value{nullptr}; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
        throw std::runtime_error("Unexpected JSON char at offset " + std::to_string(pos_));
    }

    void expect(std::string_view lit) {
        if (s_.substr(pos_, lit.size()) != lit) {
            throw std::runtime_error("Expected JSON literal: " + std::string(lit));
        }
        pos_ += lit.size();
    }

    std::string parse_string() {
        if (get() != '"') throw std::runtime_error("Expected '\"'");
        std::string out;
        while (pos_ < s_.size()) {
            char c = get();
            if (c == '"') return out;
            if (c == '\\') {
                char e = get();
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) throw std::runtime_error("Truncated unicode escape");
                        unsigned int cp = static_cast<unsigned int>(
                            std::strtoul(std::string(s_.substr(pos_, 4)).c_str(), nullptr, 16));
                        pos_ += 4;
                        if (cp < 0x80) out.push_back(static_cast<char>(cp));
                        else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    Value parse_number() {
        size_t start = pos_;
        bool is_float = false;
        if (peek() == '-') ++pos_;
        while (std::isdigit(static_cast<unsigned char>(peek()))) ++pos_;
        if (peek() == '.') {
            is_float = true;
            ++pos_;
            while (std::isdigit(static_cast<unsigned char>(peek()))) ++pos_;
        }
        if (peek() == 'e' || peek() == 'E') {
            is_float = true;
            ++pos_;
            if (peek() == '+' || peek() == '-') ++pos_;
            while (std::isdigit(static_cast<unsigned char>(peek()))) ++pos_;
        }
        std::string num(s_.substr(start, pos_ - start));
        if (is_float) return Value{std::strtod(num.c_str(), nullptr)};
        return Value{static_cast<int64_t>(std::strtoll(num.c_str(), nullptr, 10))};
    }

    Value parse_array() {
        get(); // '['
        Array arr;
        skip_ws();
        if (peek() == ']') { get(); return Value{std::move(arr)}; }
        while (true) {
            arr.push_back(parse_value());
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
        }
        return Value{std::move(arr)};
    }

    Value parse_object() {
        get(); // '{'
        Object obj;
        skip_ws();
        if (peek() == '}') { get(); return Value{std::move(obj)}; }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (get() != ':') throw std::runtime_error("Expected ':' in JSON object");
            obj.emplace(std::move(key), parse_value());
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
        }
        return Value{std::move(obj)};
    }
};

inline Value parse(std::string_view src) {
    return Parser(src).parse();
}

} // namespace mini_json
