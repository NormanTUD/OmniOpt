<?php
	function ao_escape($value): string {
		return htmlspecialchars((string)$value, ENT_QUOTES | ENT_SUBSTITUTE, "UTF-8");
	}

	function ao_safe_tools_file(string $name, string $base): ?string {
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
		if ($size === false || $size > 8 * 1024 * 1024) {
			return null;
		}
		return $candidate;
	}
?>
