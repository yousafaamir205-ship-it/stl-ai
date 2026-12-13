# bpe_tokenizer

Self-contained C++17 header-only byte-level Byte-Pair Encoding (BPE) tokenizer supporting lossless UTF-8/byte encoding, special tokens, and vocabulary serialization to streams or files.

## Requirements

- C++17 compatible compiler
- Standard C++17 STL only

## How to Include

```cpp
#include "bpe_tokenizer.hpp"
```

All symbols reside in `namespace ai::bpe_tokenizer`.

## API Reference

### `BPETokenizer`

- `explicit BPETokenizer(std::vector<std::string> special_tokens = {})`
- `void add_special_token(const std::string& token)`
- `void train(const std::vector<std::string>& corpus, std::size_t vocab_size)`
- `std::vector<int> encode(const std::string& text) const`
- `std::string decode(const std::vector<int>& ids, bool skip_special_tokens = false) const`
- `void save_vocab(std::ostream& os) const`
- `void save_vocab(const std::string& filepath) const`
- `void load_vocab(std::istream& is)`
- `void load_vocab(const std::string& filepath)`
- `std::size_t vocab_size() const`
- `int token_to_id(const std::string& token) const`
- `std::string id_to_token(int id) const`
- `bool is_special_token(int id) const`
- `const std::vector<std::string>& special_tokens() const`
- `const std::vector<std::pair<int, int>>& merges() const`

## Complete Example

```cpp
#include "bpe_tokenizer.hpp"
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main() {
    using namespace ai::bpe_tokenizer;

    BPETokenizer tok({"<pad>", "<bos>", "<eos>"});
    std::vector<std::string> corpus = {
        "low lower lowest",
        "new newer newest",
        "wide wider widest"
    };

    tok.train(corpus, 275);
    std::cout << "Trained vocab size: " << tok.vocab_size()
              << " merges: " << tok.merges().size() << "\n";

    std::string input = "<bos>newest lowest<eos>";
    auto ids = tok.encode(input);
    std::cout << "Token count: " << ids.size() << "\n";

    std::string decoded = tok.decode(ids, false);
    std::string clean = tok.decode(ids, true);
    std::cout << "Decoded: " << decoded << "\n";
    std::cout << "Without specials: " << clean << "\n";

    std::stringstream ss;
    tok.save_vocab(ss);

    BPETokenizer reloaded;
    reloaded.load_vocab(ss);
    std::cout << "Reloaded roundtrip matches: "
              << (reloaded.encode(input) == ids ? "true" : "false") << "\n";

    return 0;
}
```
