#!/usr/bin/env ruby
# frozen_string_literal: true

# Smoke test for the `ruby` feature (P4): loads the reference shim extension
# (tests/ruby_ext, built by scripts/ruby_ffi_smoke.sh) into a REAL Ruby VM
# and drives the REAL engine over REAL fixture dictionaries — no mocks.
#
# Usage: scripts/ruby_ffi_smoke.sh (stages the built cdylib on $LOAD_PATH
# first). Expectations marked "conformance vector" are frozen by the gem's
# exported vectors (tests/fixtures/vectors.jsonl), not hand-written.

FIXTURES_DIR = ENV.fetch("KOTOSHU_FIXTURES_DIR") do
  File.expand_path("fixtures", __dir__)
end

unless Dir.exist?(FIXTURES_DIR)
  warn "ruby_ffi_smoke: fixtures not found at #{FIXTURES_DIR} —" \
       " run scripts/sync_conformance.sh first (KOTOSHU_GEM_DIR=... if needed)"
  exit 1
end

require "kotoshu_ruby_ext"

$failures = 0
$assertions = 0

def assert(label, condition)
  $assertions += 1
  if condition
    puts "PASS #{label}"
  else
    $failures += 1
    puts "FAIL #{label}"
  end
end

def assert_equal(label, expected, actual)
  assert("#{label} (expected #{expected.inspect}, got #{actual.inspect})",
         expected == actual)
end

# --- Module surface -------------------------------------------------------

assert("Kotoshu::Native is defined", defined?(Kotoshu::Native) == "constant")
assert("VERSION is a dotted triple String",
       Kotoshu::Native::VERSION.is_a?(String) && Kotoshu::Native::VERSION.match?(/\A\d+\.\d+\.\d+\z/))
assert_equal("available? is true", true, Kotoshu::Native.available?)
assert("Error is a RuntimeError subclass",
       Kotoshu::Native::Error.ancestors.include?(RuntimeError))

# --- The gem's `en` test dictionary ---------------------------------------
# Every vector on this dictionary is frozen in vectors.jsonl; "helo" IS a
# word here, so its suggest list is empty (words the dictionary accepts get
# no suggestions — gem behavior).

test_dic = File.join(FIXTURES_DIR, "spec/fixtures/dictionaries/hunspell/test")
dictionary = Kotoshu::Native::Dictionary.load("#{test_dic}.aff", "#{test_dic}.dic")
assert("Dictionary instance", dictionary.is_a?(Kotoshu::Native::Dictionary))
assert_equal("correct?('hello') — conformance vector", true, dictionary.correct?("hello"))
assert_equal("correct?('ruby') — conformance vector", false, dictionary.correct?("ruby"))
assert_equal("correct?('helo') is a listed word", true, dictionary.correct?("helo"))
assert_equal("suggest('helo', 5) — conformance vector (accepted words suggest nothing)",
             [], dictionary.suggest("helo", 5))
assert_equal("suggest default limit path", [], dictionary.suggest("helo"))

# --- The `base` integrational dictionary ----------------------------------
# The dictionary behind the canonical "hlelo" → "hello" conformance example.

base_dic = File.join(FIXTURES_DIR, "spec/integrational/fixtures/base")
base = Kotoshu::Native::Dictionary.load("#{base_dic}.aff", "#{base_dic}.dic")
assert_equal("base correct?('hello')", true, base.correct?("hello"))
assert_equal("base correct?('hlelo') — conformance vector", false, base.correct?("hlelo"))
# Confidences follow the enhanced score (continuous log-scale rank when
# the embedded map covers the word, frequency bonus otherwise) — the
# same values the C-ABI conformance asserts.
assert_equal("base suggest('hlelo', 5) — conformance vector",
             [{ "word" => "hello", "distance" => 1, "confidence" => 0.475,
                "source" => "symspell" },
              { "word" => "help", "distance" => 2,
                "confidence" => 0.31666666666666665, "source" => "symspell" },
              { "word" => "hero", "distance" => 2,
                "confidence" => 0.31666666666666665, "source" => "symspell" },
              { "word" => "hell", "distance" => 2,
                "confidence" => 0.31666666666666665, "source" => "symspell" },
              { "word" => "heel", "distance" => 2,
                "confidence" => 0.31666666666666665, "source" => "symspell" }],
             base.suggest("hlelo", 5))

suggestions = base.suggest("helo", 5)
assert("base suggest('helo', 5) includes 'hello'",
       suggestions.any? { |suggestion| suggestion["word"] == "hello" })
if suggestions.empty?
  assert("suggestion row shape", false)
else
  row = suggestions.first
  assert("row is a Hash of exactly the gem Suggestion fields",
         row.is_a?(Hash) && row.keys.sort == %w[confidence distance source word])
  assert("distance is an Integer", row["distance"].is_a?(Integer))
  assert("confidence is a Float in [0, 1]",
         row["confidence"].is_a?(Float) && row["confidence"].between?(0.0, 1.0))
  assert("source is a strategy String",
         row["source"].is_a?(String) &&
         %w[symspell edit_distance phonetic keyboard_proximity ngram].include?(row["source"]))
end
assert("default-limit suggest stays within the limit", base.suggest("hlelo").length <= 5)

# --- Error surface --------------------------------------------------------

begin
  Kotoshu::Native::Dictionary.load("/nonexistent-kotoshu.aff", "/nonexistent-kotoshu.dic")
  assert("missing dictionary raises Kotoshu::Native::Error", false)
rescue Kotoshu::Native::Error => e
  assert("missing dictionary raises Kotoshu::Native::Error", true)
  assert("error message names the Rust failure and the path",
         e.message.include?("/nonexistent-kotoshu.aff") && e.message.include?("failed to load"))
end

# --- plan 131: the typo-retrieval surface --------------------------------
# Real frozen bi-encoder + the committed mini tier fixture; skips
# with a PASS-marked note when the typo fixtures were not synced.
MODELS_DIR = File.join(FIXTURES_DIR, "models")
TYPO_ONNX = File.join(MODELS_DIR, "typo.biencoder.onnx")
TYPO_VOCAB = File.join(MODELS_DIR, "typo.biencoder.vocab.json")
TIER_ONNX = File.expand_path(
  "../kotoshu/tests/fixtures/models/en-mini-truncated.onnx", __dir__
)
TIER_VOCAB = File.expand_path(
  "../kotoshu/tests/fixtures/models/en-mini-truncated.vocab.json", __dir__
)

if File.exist?(TYPO_ONNX) && File.exist?(TYPO_VOCAB) && defined?(Kotoshu::Native::TypoModel)
  typo = Kotoshu::Native::TypoModel.load(TYPO_ONNX, TYPO_VOCAB)
  tier = Kotoshu::Native::TypoTier.load(TIER_ONNX, TIER_VOCAB)
  engine = Kotoshu::Native::TypoEngine.new(typo, tier)

  assert("typo engine class", engine.is_a?(Kotoshu::Native::TypoEngine))

  rows = engine.typo_suggest("love")
  assert("typo suggest returns rows", rows.is_a?(Array) && !rows.empty?)
  assert("typo rows carry word and score",
         rows.first.is_a?(Hash) && %w[word score].all? { |k| rows.first.key?(k) })
  assert("typo self is excluded", rows.none? { |row| row["word"] == "love" })
  scores = rows.map { |row| row["score"] }
  assert("typo rows are score-sorted", scores == scores.sort.reverse)
  assert("typo out-of-vocab returns empty", engine.typo_suggest("qwertyuiopzz") == [])
  again = engine.typo_suggest("love")
  assert("typo suggest is deterministic", again.map { |r| r["word"] } == rows.map { |r| r["word"] })
  # Plan 136: prebuilt KTM1 matrix arming. Built from the same
  # fixtures the derived path uses, so the slates must match.
  matrix_path = ENV["KOTOSHU_TYPO_MATRIX"]
  if matrix_path && File.exist?(matrix_path)
    built = Kotoshu::Native::TypoEngine.matrix(typo, tier, matrix_path)
    assert("matrix engine class", built.is_a?(Kotoshu::Native::TypoEngine))
    a = engine.typo_suggest("love").map { |r| r["word"] }
    b = built.typo_suggest("love").map { |r| r["word"] }
    assert_equal("matrix slate matches derived", a, b)
  else
    puts "SKIP matrix arming (KOTOSHU_TYPO_MATRIX absent)"
  end
else
  puts "SKIP typo surface (fixtures or feature absent)"
end


puts "ruby ffi smoke: #{$assertions} assertions, #{$failures} failures" \
     " (kotoshu-rs #{Kotoshu::Native::VERSION}, ruby #{RUBY_VERSION})"
exit($failures.zero? ? 0 : 1)
