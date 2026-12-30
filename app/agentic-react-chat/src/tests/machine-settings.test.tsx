import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it } from 'vitest';

import { MachineSettings } from '../components/MachineSettings.js';
import { getMirrorSetting, type BackendMethods, type MachineInfo } from '../core/backend-protocol.js';
import { LocalEngine } from '../core/LocalEngine.js';
import { connectEngine } from '../core/RemoteEngine.js';
import { serveEngine } from '../core/serve-engine.js';
import { makeMemoryStore } from '../store/memory-store.js';
import { makeMemorySettingsStorage } from '../store/settings-store.js';
import { makeSocketPair } from './fake-socket.js';

afterEach(cleanup);

it('shows a pairing code, and adds, mirrors to and removes machines', async () => {
    let machines: MachineInfo[] = [];
    const methods: BackendMethods = {
        listDevices: () => [{ id: 'd1', name: 'Phone', pairedAt: 0 }],
        makePairingCode: () => ({ code: '12345678', expiresAt: Date.now() + 1000 }),
        removeDevice: async () => {},
        listMachines: () => machines,
        async addMachine(url, code) {
            if (code !== '87654321') {
                throw new Error('The pairing code is wrong.');
            }
            machines = [{ name: 'Desktop', url, isConnected: false }];
        },
        async removeMachine() {
            machines = [];
        },
    };
    const local = new LocalEngine({
        provider: { id: 'p', async *streamChat() {} }, store: makeMemoryStore(),
        settingsStorage: makeMemorySettingsStorage(),
    });
    const engine = await connectEngine({
        async connect() {
            const [client, server] = makeSocketPair();
            serveEngine(local, server, { methods: { ...methods } });
            return client;
        },
    });
    render(<MachineSettings engine={engine} />);
    expect(await screen.findByText('Phone')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Show a code' }));
    expect(await screen.findByText(/type this on the device: 1234 5678/)).toBeTruthy();

    type('Address', 'ws://desktop');
    type('Pairing code', '1');
    fireEvent.click(screen.getByRole('button', { name: 'Add machine' }));
    expect(await screen.findByText('The pairing code is wrong.')).toBeTruthy();
    type('Pairing code', '87654321');
    fireEvent.click(screen.getByRole('button', { name: 'Add machine' }));
    fireEvent.click(await screen.findByRole('switch', { name: 'Copy conversations to Desktop' }));
    expect(engine.settings.get(getMirrorSetting('Desktop'), false)).toBe(true);
    expect(screen.queryByText('The pairing code is wrong.')).toBeNull();
    fireEvent.click(screen.getAllByRole('button', { name: 'Remove' })[1]);
    await expect.poll(() => screen.queryByText('ws://desktop')).toBeNull();
    await engine.dispose();
});

function type(label: string, value: string): void {
    const field = screen.getByLabelText(label);
    fireEvent.change(field, { target: { value } });
    fireEvent.blur(field);
}
