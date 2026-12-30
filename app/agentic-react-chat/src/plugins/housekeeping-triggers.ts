/** What a housekeeping line says about the earlier text that it quotes. */
export type HousekeepingKind = 'outdated' | 'wrong' | 'done' | 'confirmed' | 'open' | 'reword';

/** The trigger words of a language, by kind, e.g. `{ done: ['Done', 'Fixed', ...], ... }`. The
 *  system prompt teaches the first `HOUSEKEEPING_PROMPT_COUNTS[kind]` of each kind; the others
 *  are accepted too. */
export type HousekeepingTriggers = Readonly<Record<HousekeepingKind, readonly string[]>>;

/** How many of the trigger words of each kind the system prompt teaches. */
export const HOUSEKEEPING_PROMPT_COUNTS: Readonly<Record<HousekeepingKind, number>> = {
    outdated: 3, wrong: 1, done: 2, confirmed: 1, open: 2, reword: 1,
};

/** The trigger words of housekeeping lines, by language code (a base language such as 'de'). Lines in any
 *  of these languages are recognized, whatever the language of the UI. */
export const HOUSEKEEPING_TRIGGERS: Readonly<Record<string, HousekeepingTriggers>> = {
    en: {
        outdated: [
            'Outdated', 'Irrelevant', 'Ignore', 'Superseded', 'Superceded', 'Obsolete', 'Stale', 'Retracted',
            'Withdrawn', 'Moot', 'Disregard', 'Never mind', 'Nevermind', 'Scratch that', 'Cancelled', 'Canceled',
            'Dropped', 'Abandoned', 'Replaced', 'No longer applies', 'Invalid',
        ],
        wrong: ['Inaccurate', 'Incorrect', 'Wrong', 'Mistaken', 'False'],
        done: [
            'Done', 'Fixed', 'Finished', 'Completed', 'Complete', 'Resolved', 'Implemented', 'Addressed',
            'Answered', 'Handled', 'Merged', '✓', '✅', '✔', '✔️',
        ],
        confirmed: ['Confirmed', 'Verified', 'Correct', 'Accurate', 'Still true', 'Still valid'],
        open: [
            'Not done', 'Waiting on you', 'Waiting for you', 'Open', 'Still open', 'Pending', 'TODO', 'To do',
            'Outstanding', 'Unresolved', 'Unanswered', 'Remaining', 'Blocked', 'Needs input', 'Needs decision',
            'Your call', 'Question for you', 'Action needed', 'Needs review', 'Awaiting',
        ],
        reword: ['Reword', 'I should reword that', 'Rephrase', 'Rewording', 'Correction'],
    },
    de: {
        outdated: ['Veraltet', 'Irrelevant', 'Ignorieren', 'Überholt', 'Hinfällig', 'Nicht mehr aktuell'],
        wrong: ['Ungenau', 'Falsch', 'Fehlerhaft', 'Unzutreffend'],
        done: ['Erledigt', 'Behoben', 'Fertig', 'Abgeschlossen', 'Umgesetzt'],
        confirmed: ['Bestätigt', 'Verifiziert', 'Korrekt', 'Stimmt'],
        open: ['Nicht erledigt', 'Wartet auf dich', 'Wartet auf Sie', 'Offen', 'Noch offen', 'Ausstehend'],
        reword: ['Umformulieren', 'Korrektur', 'Besser formuliert'],
    },
    es: {
        outdated: ['Obsoleto', 'Irrelevante', 'Ignorar', 'Desactualizado', 'Superado', 'Ya no aplica'],
        wrong: ['Inexacto', 'Incorrecto', 'Erróneo', 'Falso'],
        done: ['Hecho', 'Corregido', 'Terminado', 'Completado', 'Resuelto', 'Implementado'],
        confirmed: ['Confirmado', 'Verificado', 'Correcto'],
        open: ['Pendiente', 'Esperando tu respuesta', 'No hecho', 'Sin hacer', 'Abierto', 'Por hacer'],
        reword: ['Reformular', 'Corrección', 'Mejor dicho'],
    },
    fr: {
        outdated: ['Obsolète', 'Hors sujet', 'Ignorer', 'Dépassé', 'Périmé', 'Caduc', 'Non pertinent'],
        wrong: ['Inexact', 'Incorrect', 'Erroné', 'Faux'],
        done: ['Fait', 'Corrigé', 'Terminé', 'Résolu', 'Implémenté'],
        confirmed: ['Confirmé', 'Vérifié', 'Exact'],
        open: [
            'Pas fait', 'En attente de ta réponse', 'En attente de votre réponse', 'En attente', 'Ouvert',
            'À faire', 'Reste à faire',
        ],
        reword: ['Reformuler', 'Autrement dit', 'Correction'],
    },
    ja: {
        outdated: ['古い情報', '無関係', '無視', '廃止', '撤回'],
        wrong: ['不正確', '誤り', '間違い'],
        done: ['完了', '修正済み', '対応済み', '済み'],
        confirmed: ['確認済み', '検証済み', '正しい'],
        open: ['未完了', '回答待ち', '保留', '未対応', '未解決'],
        reword: ['言い換え', '訂正'],
    },
    ko: {
        outdated: ['오래됨', '무관함', '무시', '폐기됨', '철회'],
        wrong: ['부정확', '틀림', '잘못됨'],
        done: ['완료', '수정됨', '해결됨'],
        confirmed: ['확인됨', '검증됨', '정확함'],
        open: ['미완료', '답변 대기', '보류', '미해결', '대기 중'],
        reword: ['바꿔 말하기', '정정'],
    },
    pt: {
        outdated: ['Desatualizado', 'Irrelevante', 'Ignorar', 'Obsoleto', 'Superado'],
        wrong: ['Impreciso', 'Incorreto', 'Errado', 'Falso'],
        done: ['Feito', 'Corrigido', 'Concluído', 'Resolvido', 'Implementado'],
        confirmed: ['Confirmado', 'Verificado', 'Correto'],
        open: ['Não feito', 'Aguardando você', 'Pendente', 'Em aberto', 'A fazer'],
        reword: ['Reformular', 'Melhor dizendo', 'Correção'],
    },
    ru: {
        outdated: ['Устарело', 'Неактуально', 'Игнорировать', 'Не имеет значения', 'Отменено'],
        wrong: ['Неточно', 'Неверно', 'Ошибочно'],
        done: ['Сделано', 'Исправлено', 'Готово', 'Выполнено', 'Решено'],
        confirmed: ['Подтверждено', 'Проверено', 'Верно'],
        open: ['Не сделано', 'Ждёт вашего ответа', 'Ждет вашего ответа', 'Ожидает', 'Открыто'],
        reword: ['Переформулировать', 'Поправка', 'Уточнение'],
    },
    zh: {
        outdated: ['过时', '无关', '忽略', '已废弃', '已撤回'],
        wrong: ['不准确', '错误', '有误'],
        done: ['已完成', '已修复', '完成', '已解决'],
        confirmed: ['已确认', '已验证', '正确'],
        open: ['未完成', '等你回复', '待定', '待办', '未解决'],
        reword: ['改写', '更正'],
    },
};
