import { observer } from '@legendapp/state/react';
import { useState } from 'react';

import { Dialog } from '../common/Dialog.tsx';
import { Button } from '../common/fields.tsx';
import { answerKeyQuestion, server$ } from '../data/server.ts';
import { t } from '../i18n.ts';

/** Asks for the API key when the server wants one: the page was opened from another computer. Render it once, near
 *  the root of the page. The page cannot work without the key, so the dialog cannot be closed without one. */
export const ApiKeyDialog = observer(function ApiKeyDialog() {
    const question = server$.keyQuestion.get();
    const [key, setKey] = useState('');
    if (!question)
        return null;
    const send = () => key.trim() && answerKeyQuestion(key.trim());
    return (
        <Dialog title={t('API key needed')} width={480} onClose={() => {}} buttons={
            <Button variant="primary" disabled={!key.trim()} onClick={send}>{t('Use this key')}</Button>}>
            <p>{question.refused ? t('Strataq did not accept the API key this browser kept.') + ' ' : ''}
                {t('This page was opened from another computer, so Strataq asks for its API key. You find it on the '
                    + 'computer that runs Strataq, in the Connect your apps section of the Models tab. This browser '
                    + 'keeps it for next time.', 'api-key.question')}</p>

            <input type="text" className="mono" style={{ width: '100%' }} autoFocus value={key}
                onChange={e => setKey(e.target.value)} onKeyDown={e => e.key === 'Enter' && send()}/>
        </Dialog>);
});
