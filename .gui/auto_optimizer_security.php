<?php
	function ao_string($value): string {
		if (is_string($value)) {
			return $value;
		}
		if (is_int($value) || is_float($value)) {
			return (string)$value;
		}
		if (is_bool($value)) {
			return $value ? "1" : "";
		}
		if ($value === null) {
			return "";
		}
		$encoded = json_encode($value, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
		return is_string($encoded) ? $encoded : "";
	}

	function ao_escape($value): string {
		return htmlspecialchars(ao_string($value), ENT_QUOTES | ENT_SUBSTITUTE, "UTF-8");
	}

	function ao_int($value, int $default = 0): int {
		if (is_int($value)) {
			return $value;
		}
		if (is_float($value) && is_finite($value)) {
			return (int)$value;
		}
		if (is_string($value) && is_numeric($value)) {
			return (int)$value;
		}
		return $default;
	}

	function ao_float($value, float $default = 0.0): float {
		if ((is_int($value) || is_float($value)) && is_finite((float)$value)) {
			return (float)$value;
		}
		if (is_string($value) && is_numeric($value)) {
			return (float)$value;
		}
		return $default;
	}

	function ao_safe_tools_file(string $name, string $base, int $max_bytes = 8388608): ?string {
		if ($name === "" || strpos($name, "\0") !== false) {
			return null;
		}
		$base_real = realpath($base);
		if ($base_real === false) {
			return null;
		}
		$candidate = realpath($base_real . DIRECTORY_SEPARATOR . $name);
		if ($candidate === false) {
			return null;
		}
		$prefix = rtrim($base_real, DIRECTORY_SEPARATOR) . DIRECTORY_SEPARATOR;
		if (strpos($candidate, $prefix) !== 0) {
			return null;
		}
		if (is_link($base_real . DIRECTORY_SEPARATOR . $name) || !is_file($candidate)) {
			return null;
		}
		$size = filesize($candidate);
		if ($size === false || $size > $max_bytes) {
			return null;
		}
		return $candidate;
	}

	function ao_read_json_file(?string $path, int $max_bytes = 8388608): ?array {
		if ($path === null || !is_file($path)) {
			return null;
		}
		$size = filesize($path);
		if ($size === false || $size > $max_bytes) {
			return null;
		}
		$raw = file_get_contents($path);
		if (!is_string($raw)) {
			return null;
		}
		$decoded = json_decode($raw, true);
		return is_array($decoded) ? $decoded : null;
	}

	function ao_number($value, int $decimals = 3): string {
		if (!is_int($value) && !is_float($value)) {
			return "";
		}
		if (!is_finite((float)$value)) {
			return "";
		}
		return ao_escape(number_format((float)$value, $decimals));
	}
?>
