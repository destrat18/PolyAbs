void main(void)
{
    float x;
    float y;
    float dx;
    float a;
    float x1;
    float y1;
    float lam;

    /* GLOBAL ASSERTS */
    __ASTREE_global_assert((x;[-10.0,10.0]));
    __ASTREE_global_assert((y;[-10.0,10.0]));
    __ASTREE_global_assert((dx;[0.0,10.0]));
    __ASTREE_global_assert((a;[-10.0,10.0]));
    __ASTREE_global_assert((x1;[-10.0,10.0]));
    __ASTREE_global_assert((y1;[-10.0,10.0]));
    __ASTREE_global_assert((lam;[-10.0,10.0]));

    __ASTREE_known_range((x;[0.0,0.0]));
    __ASTREE_known_range((y;[1.0,1.0]));
    __ASTREE_known_range((dx;[0.2,0.2]));
    __ASTREE_known_range((a;[2.0,2.0]));
    __ASTREE_known_range((x1;[-10.0,10.0]));
    __ASTREE_known_range((y1;[-10.0,10.0]));
    __ASTREE_known_range((lam;[-10.0,10.0]));

    while (x < a) {
        x1 = (x + dx);
        y1 = lam;
        y1 = (y1 * y);
        y1 = (y1 * dx);
        y1 = (y + y1);
        x = x1;
        y = y1;
    }
    __ASTREE_log_vars((x, y, dx, a, x1, y1, lam));
    __ASTREE_assert((
        (x >= -10.0f && x <= 10.0f && y >= 6.0f && y <= 10.0f && dx >= 0.0f && dx <= 10.0f && a >= -10.0f && a <= 10.0f && x1 >= -10.0f && x1 <= 10.0f && y1 >= -10.0f && y1 <= 10.0f && lam >= -10.0f && lam <= 10.0f)
    ));
}
