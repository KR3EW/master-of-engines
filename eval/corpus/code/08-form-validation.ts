// Runtime validation of form input with precise result types.
// Each rule returns either the cleaned value or a message for the user.

export type Result<T> = { ok: true; value: T } | { ok: false; message: string };

type Rule<T> = (raw: string) => Result<T>;

const ok = <T>(value: T): Result<T> => ({ ok: true, value });
const fail = <T = never>(message: string): Result<T> => ({ ok: false, message });

export const required: Rule<string> = (raw) => {
  const text = raw.trim();
  return text.length > 0 ? ok(text) : fail("This field is required.");
};

export function length(min: number, max: number): Rule<string> {
  return (raw) => {
    const text = raw.trim();
    if (text.length < min) return fail(`Use at least ${min} characters.`);
    if (text.length > max) return fail(`Use at most ${max} characters.`);
    return ok(text);
  };
}

export function integer(min: number, max: number): Rule<number> {
  return (raw) => {
    const text = raw.trim();
    if (!/^-?\d+$/.test(text)) return fail("Enter a whole number.");
    const value = Number(text);
    if (value < min || value > max) return fail(`Enter a number from ${min} to ${max}.`);
    return ok(value);
  };
}

export const isoDate: Rule<Date> = (raw) => {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(raw.trim());
  if (match === null) return fail("Use the format YYYY-MM-DD.");
  const [year, month, day] = match.slice(1).map(Number);
  const date = new Date(Date.UTC(year, month - 1, day));
  // The constructor rolls over invalid dates (31 February becomes 3 March); reject those.
  const same =
    date.getUTCFullYear() === year && date.getUTCMonth() === month - 1 && date.getUTCDate() === day;
  return same ? ok(date) : fail("This date does not exist.");
};

export function oneOf<const Options extends readonly string[]>(options: Options): Rule<Options[number]> {
  return (raw) => {
    const text = raw.trim();
    return (options as readonly string[]).includes(text)
      ? ok(text as Options[number])
      : fail(`Choose one of: ${options.join(", ")}.`);
  };
}

type Schema = Record<string, Rule<unknown>>;
type Output<S extends Schema> = { [K in keyof S]: S[K] extends Rule<infer T> ? T : never };
type Errors<S extends Schema> = Partial<Record<keyof S, string>>;

/** Applies every rule and returns either all cleaned values or all messages. */
export function validate<S extends Schema>(
  schema: S,
  input: Record<string, string | undefined>,
): { ok: true; values: Output<S> } | { ok: false; errors: Errors<S> } {
  const values: Record<string, unknown> = {};
  const errors: Errors<S> = {};
  let failed = false;

  for (const key of Object.keys(schema) as (keyof S & string)[]) {
    const result = schema[key](input[key] ?? "");
    if (result.ok) {
      values[key] = result.value;
    } else {
      errors[key] = result.message;
      failed = true;
    }
  }
  return failed ? { ok: false, errors } : { ok: true, values: values as Output<S> };
}

// Example

const booking = {
  name: length(2, 60),
  guests: integer(1, 12),
  arrival: isoDate,
  room: oneOf(["single", "double", "family"] as const),
};

const checked = validate(booking, {
  name: "  Mira Talvik ",
  guests: "3",
  arrival: "2025-02-30",
  room: "suite",
});

if (checked.ok) {
  // checked.values.room has the type "single" | "double" | "family"
  console.log(`${checked.values.name}: ${checked.values.guests} guests in a ${checked.values.room} room`);
} else {
  // { arrival: "This date does not exist.", room: "Choose one of: single, double, family." }
  console.log(checked.errors);
}
