import React, { useEffect, useState } from 'react';

import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import type { PartStyle, QuestionRecord } from '../types.js';

/** Props for `QuestionCard`. */
export interface QuestionCardProps extends PartStyle {
    record: QuestionRecord;
    /** Called when the user submits an answer to a pending question. */
    onAnswer?: (questionId: string, answer: string, selectedOptions?: string[]) => void;
    /** Optional handler allowing the user to cancel a pending question. */
    onCancel?: (questionId: string) => void;
}

/** Interactive card for an agent `ask_user` question: single/multi-select options, optional
 *  free-text input, async indicator badge, live expiration countdown, and settled summary. */
export const QuestionCard = reactive(function QuestionCard(p: QuestionCardProps) {
    const { record } = p;
    const [selected, setSelected] = useState<string[]>([]);
    const [freeText, setFreeText] = useState('');
    const [remainingSec, setRemainingSec] = useState<number | undefined>(() =>
        computeRemainingSeconds(record.expiresAt, record.status),
    );

    useEffect(() => {
        if (record.status !== 'pending' || record.expiresAt === undefined) {
            setRemainingSec(undefined);
            return;
        }
        const expiresAt = record.expiresAt;
        const update = () => {
            setRemainingSec(Math.max(0, Math.ceil((expiresAt - Date.now()) / 1000)));
        };
        update();
        const timer = setInterval(update, 1000);
        return () => {
            clearInterval(timer);
        };
    }, [record.expiresAt, record.status]);

    const allowFreeText = record.allowFreeText !== false;
    const hasOptions = Boolean(record.options && record.options.length > 0);
    const trimmedText = freeText.trim();
    const canSubmit = selected.length > 0 || trimmedText.length > 0;

    return (
        <div
            {...makePartProps(
                p,
                cx('arc-question-card', `arc-question-${record.status}`,
                    record.source === 'harness' && 'arc-question-harness'),
            )}
            data-question-id={record.id}
            data-status={record.status}
        >
            <div className="arc-question-header">
                <div className="arc-question-prompt">{record.question}</div>
                <div className="arc-question-badges">
                    {record.source === 'harness' && (
                        <span className="arc-question-source" title={t('This question comes from the agent harness, '
                            + 'not from the model')}>
                            {t('Permission')}
                        </span>
                    )}
                    {record.async && (
                        <span className="arc-question-async-badge">
                            {t('Agent continues while waiting')}
                        </span>
                    )}
                    {record.status === 'pending' && remainingSec !== undefined && (
                        <span
                            className="arc-question-countdown"
                            aria-live="off"
                            data-remaining-seconds={remainingSec}
                        >
                            {t('Expires in {time}', { time: formatCountdown(remainingSec) })}
                        </span>
                    )}
                </div>
            </div>
            {record.detail && <pre className="arc-question-detail">{record.detail}</pre>}

            {record.status === 'pending' ? (
                <form className="arc-question-form" onSubmit={handleSubmit}>
                    {hasOptions && (
                        <div
                            className="arc-question-options"
                            role="group"
                            aria-label={t('Options')}
                        >
                            {record.options!.map(option => {
                                const isSelected = selected.includes(option);
                                return (
                                    <button
                                        key={option}
                                        type="button"
                                        aria-pressed={isSelected}
                                        className={cx(
                                            'arc-question-option',
                                            isSelected && 'arc-question-option-selected',
                                        )}
                                        onClick={() => handleToggleOption(option)}
                                    >
                                        {option}
                                    </button>
                                );
                            })}
                        </div>
                    )}

                    {allowFreeText && (
                        <input
                            type="text"
                            className="arc-question-input"
                            aria-label={t('Your answer')}
                            placeholder={t('Type an answer...')}
                            value={freeText}
                            onChange={e => setFreeText(e.target.value)}
                        />
                    )}

                    <div className="arc-question-actions">
                        <button
                            type="submit"
                            className="arc-question-submit"
                            disabled={!canSubmit}
                        >
                            {t('Submit')}
                        </button>
                        {p.onCancel && (
                            <button
                                type="button"
                                className="arc-question-cancel"
                                onClick={() => p.onCancel?.(record.id)}
                            >
                                {t('Cancel')}
                            </button>
                        )}
                    </div>
                </form>
            ) : (
                <div className="arc-question-settled">
                    {renderSettledSummary(record)}
                </div>
            )}
        </div>
    );

    function handleToggleOption(option: string) {
        if (record.allowMultiple) {
            setSelected(prev =>
                prev.includes(option) ? prev.filter(item => item !== option) : [...prev, option],
            );
        } else {
            setSelected(prev => (prev.length === 1 && prev[0] === option ? [] : [option]));
        }
    }

    function handleSubmit(event?: React.FormEvent) {
        event?.preventDefault();
        if (!canSubmit || record.status !== 'pending') {
            return;
        }
        const answer = buildAnswerText(selected, trimmedText);
        const optionsArg = selected.length > 0 ? selected : undefined;
        p.onAnswer?.(record.id, answer, optionsArg);
    }
});

function computeRemainingSeconds(expiresAt: number | undefined, status: QuestionRecord['status']): number | undefined {
    if (status !== 'pending' || expiresAt === undefined) {
        return undefined;
    }
    return Math.max(0, Math.ceil((expiresAt - Date.now()) / 1000));
}

function formatCountdown(totalSeconds: number): string {
    if (totalSeconds < 60) {
        return `${totalSeconds}s`;
    }
    const mins = Math.floor(totalSeconds / 60);
    const secs = totalSeconds % 60;
    return secs > 0 ? `${mins}m ${secs}s` : `${mins}m`;
}

function buildAnswerText(selected: readonly string[], trimmedText: string): string {
    if (selected.length > 0 && trimmedText.length > 0) {
        return `${selected.join(', ')}: ${trimmedText}`;
    }
    if (trimmedText.length > 0) {
        return trimmedText;
    }
    return selected.join(', ');
}

function renderSettledSummary(record: QuestionRecord): React.ReactNode {
    if (record.status === 'answered') {
        const answerText = record.answer ?? record.selectedOptions?.join(', ') ?? '';
        return (
            <>
                <span className="arc-question-status-label">{t('Answered')}</span>
                {answerText && <span className="arc-question-answer">{answerText}</span>}
            </>
        );
    }
    if (record.status === 'timed_out') {
        return <span className="arc-question-status-label">{t('Timed out')}</span>;
    }
    return <span className="arc-question-status-label">{t('Cancelled')}</span>;
}
