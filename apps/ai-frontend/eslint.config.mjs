import { dirname } from "path";
import { fileURLToPath } from "url";
import { FlatCompat } from "@eslint/eslintrc";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

const compat = new FlatCompat({
  baseDirectory: __dirname,
});

const eslintConfig = [
  ...compat.extends("next/core-web-vitals", "next/typescript"),
  {
    // File do Next / openapi-typescript sinh ra: không sửa tay, không lint.
    ignores: ["node_modules/**", ".next/**", "out/**", "build/**", "next-env.d.ts", "src/lib/api/schema.d.ts"],
  },
];

export default eslintConfig;
