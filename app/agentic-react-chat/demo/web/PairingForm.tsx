import { useState, type FormEvent } from 'react';

/** Asks for the code that pairs this device with the backend. */
export function PairingForm(p: { pair(code: string, name: string): Promise<void> }) {
    const [error, setError] = useState('');
    return (
        <form className="demo-pairing" onSubmit={submit}>
            <h1>Pair this device</h1>
            <p>
                On the computer that runs the demo, open Settings, Machines, and choose &quot;Show a code&quot;. The
                demo also prints a code when it starts.
            </p>
            <label>Code <input name="code" inputMode="numeric" autoComplete="off" autoFocus required /></label>
            <label>Name of this device <input name="name" defaultValue={guessDeviceName()} required /></label>
            <button type="submit">Pair</button>
            {error && <p role="alert">{error}</p>}
        </form>
    );

    function submit(event: FormEvent<HTMLFormElement>) {
        event.preventDefault();
        const data = new FormData(event.currentTarget);
        setError('');
        p.pair(String(data.get('code')), String(data.get('name')))
            .catch(cause => setError(cause instanceof Error ? cause.message : String(cause)));
    }
}

function guessDeviceName(): string {
    return /iPhone|iPad|Android/.exec(navigator.userAgent)?.[0] ?? 'Browser';
}
