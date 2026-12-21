import js from "@eslint/js";
import tseslint from "typescript-eslint";
export default tseslint.config(
    js.configs.recommended,
    ...tseslint.configs.recommended,
    {
        files: ["**/*.ts", "**/*.tsx"],
        languageOptions: {
            globals: {
                window: "readonly",
                document: "readonly",
                fetch: "readonly",
                Headers: "readonly",
                AbortSignal: "readonly",
                URLSearchParams: "readonly",
                setTimeout: "readonly",
                clearTimeout: "readonly",
                console: "readonly",
                RequestInit: "readonly",
            },
        },
    },
);
