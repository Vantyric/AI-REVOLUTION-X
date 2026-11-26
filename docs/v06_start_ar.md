# تشغيل REVOLUTION-X

تحتوي حزمة Python على واجهة محادثة وواجهة API. شغّل الأمر
`revolution-x-serve` بعد تثبيت الحزمة. وضع الأدوات الافتراضي يدعم الحساب
المباشر ويكتب مصدر الإجابة.

على Apple Silicon ثبّت الإضافة `mac` وحدد `RX_BACKEND=mlx` ومسار
`RX_MODEL` لنسخة MLX محلية. على معالج CPU أو CUDA ثبّت `portable`
واستخدم `RX_BACKEND=transformers` ونسخة أوزان Transformers محلية.
تتضمن وثائق إعادة التجربة طريقة بناء الحاوية وتشغيلها وإعادة تدريب الأوزان.
[وثائق إعادة التجربة](v06_reproduction.md)
